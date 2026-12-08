"""Recent torso joint states, to place the head D435 at an image's stamp.

``/joint_states`` from ``tools/w1_joint_bridge.sh`` arrives at about 20 Hz, so the
newest sample is usually not the one that matches an image. While the waist
moves, using it anyway turns the joint speed times the latency into a camera
pose error. This buffer interpolates the joints at the image stamp and says
whether the torso was still around it: only then is a D435 tag reading
trusted for the chassis pose or for arm targets.
"""


class JointBuffer:
    def __init__(self, seconds=3.0):
        self.seconds = seconds
        self.items = []  # (t, {name: value}), all names present in every item

    def add(self, t, values):
        """Add a sample; names missing from it keep their previous value."""
        if self.items:
            if t <= self.items[-1][0]:
                return
            values = dict(self.items[-1][1], **values)
        self.items.append((t, dict(values)))
        while self.items and self.items[-1][0] - self.items[0][0] > self.seconds:
            self.items.pop(0)

    def latest(self):
        return self.items[-1] if self.items else None

    def at(self, t, slack=0.25):
        """Joints at ``t`` (linear interpolation); the end values up to ``slack`` s outside the buffer."""
        if not self.items:
            return None
        first, last = self.items[0], self.items[-1]
        if t <= first[0]:
            return dict(first[1]) if first[0] - t <= slack else None
        if t >= last[0]:
            return dict(last[1]) if t - last[0] <= slack else None
        lo, hi = 0, len(self.items) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.items[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        (t0, a), (t1, b) = self.items[lo], self.items[hi]
        w = (t - t0) / (t1 - t0)
        return {n: a[n] + w * (b.get(n, a[n]) - a[n]) for n in a}

    def still(self, t, window, tolerances, slack=0.25):
        """Whether every joint stayed within its tolerance from ``t - window`` to ``t``.

        ``tolerances``: {name: largest allowed change}; joints not named use the
        largest given. Returns ``(still, spans)`` with each joint's change
        (max - min) over the window; ``(False, {})`` when the buffer does not
        cover the window (startup, or joint states stopped).
        """
        start = self.at(t - window, slack=0.0)
        end = self.at(t, slack=slack)
        if start is None or end is None:
            return False, {}
        inside = [v for s, v in self.items if t - window < s < t]
        default = max(tolerances.values()) if tolerances else 0.0
        spans = {}
        for name in end:
            values = [start[name], end[name]] + [v[name] for v in inside]
            spans[name] = max(values) - min(values)
        ok = all(span <= tolerances.get(name, default) for name, span in spans.items())
        return ok, spans
