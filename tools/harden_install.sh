#!/usr/bin/env bash
# Replace this workspace's Python node sources in the INSTALL space with
# sourceless bytecode (.pyc), so the deployed robot carries no readable .py.
#
# WHY/HOW:
#   * Each .py under install/<pkg>/lib/python3.*/site-packages/<pkg>/ is compiled
#     to a legacy-layout "<name>.pyc" beside it, then the .py is deleted. Python
#     imports the bare .pyc as a sourceless module. The .pyc sits where the .py
#     was, so __file__-relative data lookups (config/, web/, urdf/) still resolve
#     exactly as before. Empty __init__.py files are left as-is so packages import.
#     Uses ONLY the Python standard library — no cython, no gcc, no python3-dev,
#     nothing added to the system toolchain.
#
#   * PROTECTION IS LOW. .pyc is decompilable (decompyle3 / pycdc). This stops
#     casual copying and removes readable source; it is NOT a barrier against a
#     determined competitor. For real reverse-engineering resistance you need
#     native compilation (Cython/Nuitka), which needs a compiler.
#
#   * RUN THIS ON THE ROBOT, with the SAME python3 that runs the nodes. Bytecode
#     is tied to the Python version (3.10 here); a .pyc built on a different
#     Python will refuse to import. (It is CPU-independent, unlike a .so.)
#
#   * RUN THIS AFTER `colcon build`. It rewrites the live install/ tree. Running
#     colcon build again restores the .py and undoes this, so re-run it after
#     every rebuild, as the final step before the robot goes to work.
#
# Usage:
#   tools/harden_install.sh                 # compile + strip, in place
#   tools/harden_install.sh --dry-run       # list what would be stripped, do nothing
#   tools/harden_install.sh --strip-docstrings   # also drop docstrings (optimize=2)
#   tools/harden_install.sh --verify        # after stripping, import every module
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALL="$ROOT/install"
export INSTALL          # used by the embedded python for relative-path display

DRY=0
VERIFY=0
OPTIMIZE=0          # 0 keeps docstrings/asserts (safest); 2 strips them

# Modules to leave as readable source. Add names (without .py) here if a module
# must introspect its own source, or if you accept keeping it in the clear.
KEEP_SOURCE=( "__init__" )

say()  { printf '\n== %s\n' "$*"; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run)          DRY=1 ;;
    --verify)           VERIFY=1 ;;
    --strip-docstrings) OPTIMIZE=2 ;;
    -h|--help)          grep -E '^#( |$)' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)                  die "unknown argument: $1 (see --help)" ;;
  esac
  shift
done

# ---- preconditions (standard library only) -------------------------------
[ -d "$INSTALL" ] || die "no $INSTALL — run colcon build first"
command -v python3 >/dev/null 2>&1 || die "python3 not found"
PYVER="$(python3 -c 'import sys;print("%d.%d"%sys.version_info[:2])')"

say "python=$PYVER  optimize=$OPTIMIZE  dry_run=$DRY"
[ "$OPTIMIZE" -eq 2 ] && warn "optimize=2 also removes 'assert' statements; make sure no node relies on assert side effects."

# ---- find the workspace's python packages in the install space -----------
# A package dir is one holding __init__.py under .../site-packages/.
mapfile -t PKG_DIRS < <(
  find "$INSTALL" -type f -name '__init__.py' -path '*/site-packages/*' \
    -printf '%h\n' | sort -u
)
[ "${#PKG_DIRS[@]}" -gt 0 ] || die "no python packages found under $INSTALL/*/lib/python*/site-packages/ — did colcon build finish, and is this a plain (non --symlink-install) build?"

# ---- pre-flight warning: modules that name a sibling .py file ------------
# Those break once that sibling becomes a .pyc (e.g. calib_layout -> floor_scene.py).
HITS="$(grep -rnE '"[A-Za-z0-9_]+\.py"|'"'"'[A-Za-z0-9_]+\.py'"'" "${PKG_DIRS[@]}" 2>/dev/null \
          | grep -vE '\.pyc' || true)"
if [ -n "$HITS" ]; then
  warn "these reference a .py file by name; that lookup changes once it is a .pyc:"
  printf '%s\n' "$HITS" | sed 's/^/    /' >&2
  warn "if any is on the robot's runtime path, add the referenced module to KEEP_SOURCE."
fi

# ---- dry run: just list targets ------------------------------------------
say "${#PKG_DIRS[@]} package(s):"
printf '  %s\n' "${PKG_DIRS[@]}"

if [ "$DRY" -eq 1 ]; then
  say "dry run — would compile+strip (excluding ${KEEP_SOURCE[*]}):"
  for d in "${PKG_DIRS[@]}"; do
    find "$d" -type f -name '*.py' | while read -r py; do
      b="$(basename "$py" .py)"
      skip=0; for k in "${KEEP_SOURCE[@]}"; do [ "$b" = "$k" ] && skip=1; done
      [ "$skip" -eq 0 ] && echo "  $py"
    done
  done
  exit 0
fi

# ---- compile each .py -> sourceless .pyc, then delete the .py ------------
# Done in one Python pass so the compile and the strip can't drift apart.
KEEP_CSV="$(IFS=,; echo "${KEEP_SOURCE[*]}")"
python3 - "$OPTIMIZE" "$KEEP_CSV" "${PKG_DIRS[@]}" <<'PY'
import os, sys, py_compile

optimize = int(sys.argv[1])
keep = set(filter(None, sys.argv[2].split(",")))
pkg_dirs = sys.argv[3:]

done = 0
for d in pkg_dirs:
    for root, dirs, files in os.walk(d):
        # don't descend into bytecode caches; remove them as we go
        if "__pycache__" in dirs:
            cache = os.path.join(root, "__pycache__")
            for f in os.listdir(cache):
                os.remove(os.path.join(cache, f))
            os.rmdir(cache)
            dirs.remove("__pycache__")
        for f in files:
            if not f.endswith(".py"):
                continue
            name = f[:-3]
            if name in keep:
                continue
            src = os.path.join(root, f)
            pyc = os.path.join(root, name + ".pyc")   # legacy layout, beside source
            py_compile.compile(
                src, cfile=pyc, optimize=optimize, doraise=True,
                invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
            )
            os.remove(src)
            done += 1
            print(f"  ok  {os.path.relpath(pyc, os.environ.get('INSTALL', '/'))}")
print(f"\ncompiled+stripped {done} module(s)")
PY

# ---- report what remains -------------------------------------------------
say "done. remaining .py under the packages (should be only __init__.py etc.):"
LEFT="$(for d in "${PKG_DIRS[@]}"; do find "$d" -name '*.py'; done)"
if [ -n "$LEFT" ]; then printf '  %s\n' $LEFT; else echo "  (none)"; fi

# ---- optional: import every stripped module via the installed env --------
if [ "$VERIFY" -eq 1 ]; then
  say "verify: importing each stripped module"
  [ -f "$INSTALL/setup.bash" ] || die "no $INSTALL/setup.bash to source for verify"
  fail=0
  for d in "${PKG_DIRS[@]}"; do
    pkg="$(basename "$d")"
    while IFS= read -r pyc; do
      mod="$(basename "$pyc" .pyc)"
      [ "$mod" = "__init__" ] && continue
      if bash -c "set -e; source '$INSTALL/setup.bash' >/dev/null 2>&1; \
                  python3 -c 'import importlib; importlib.import_module(\"$pkg.$mod\")'" \
                  >/dev/null 2>&1; then
        echo "  import ok  $pkg.$mod"
      else
        echo "  IMPORT FAIL  $pkg.$mod" >&2; fail=1
      fi
    done < <(find "$d" -name '*.pyc')
  done
  [ "$fail" -eq 0 ] || die "some modules did not import — check the Python version matches, then re-run colcon build to restore .py"
fi

say "install/ hardened. Deploy ONLY the install/ tree to the robot; do not copy src/."
