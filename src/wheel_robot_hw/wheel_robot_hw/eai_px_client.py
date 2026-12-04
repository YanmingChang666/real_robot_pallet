"""Minimal HTTP client for EAI-PX Backend on the NX (default http://127.0.0.1:8800)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional


class EaiPxError(RuntimeError):
    pass


class EaiPxClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8800", owner: str = "real_robot_pallet", timeout_s: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.owner = owner
        self.timeout_s = timeout_s

    def _request(self, method: str, path: str, body: Optional[dict] = None) -> Any:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            method=method,
            headers={
                "Content-Type": "application/json",
                "X-Owner": self.owner,
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                raw = response.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise EaiPxError(f"{method} {path}: HTTP {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            raise EaiPxError(f"{method} {path}: {error}") from error

    def status(self) -> dict:
        return self._request("GET", "/api/robot/status")

    def state(self) -> dict:
        return self._request("GET", "/api/robot/state")

    def describe(self) -> dict:
        return self._request("GET", "/api/robot/describe")

    def claim(self, label: str = "real_robot_pallet") -> dict:
        return self._request("POST", "/api/robot/claim", {"label": label})

    def release(self) -> dict:
        return self._request("POST", "/api/robot/release", {})

    def heartbeat(self) -> dict:
        return self._request("POST", "/api/robot/heartbeat", {})

    def enable(self, part: str = "arms") -> dict:
        return self._request("POST", "/api/robot/enable", {"part": part})

    def disable(self, part: str = "arms") -> dict:
        return self._request("POST", "/api/robot/disable", {"part": part})

    def stop(self, reason: str = "pallet stack stop") -> dict:
        return self._request("POST", "/api/robot/stop", {"reason": reason})

    def resume(self) -> dict:
        return self._request("POST", "/api/robot/resume", {})

    def action(self, values: List[float], baseline: Optional[List[float]] = None) -> dict:
        body: Dict[str, Any] = {"values": list(values)}
        if baseline is not None:
            body["baseline"] = list(baseline)
        return self._request("POST", "/api/robot/action", body)

    def command_positions(self, positions: Dict[str, float], baseline: Optional[Dict[str, float]] = None) -> dict:
        body: Dict[str, Any] = {"positions": dict(positions)}
        if baseline is not None:
            body["baseline"] = dict(baseline)
        return self._request("POST", "/api/robot/command", body)

    def torso_command(self, positions: Dict[str, float], baseline: Optional[Dict[str, float]] = None) -> dict:
        body: Dict[str, Any] = {"positions": dict(positions)}
        if baseline is not None:
            body["baseline"] = dict(baseline)
        return self._request("POST", "/api/robot/torso/command", body)
