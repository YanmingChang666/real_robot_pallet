"""Goal queue of the tile navigator: request parsing, queue order and cancelling.

Plain Python (no ROS), so the scheduling rules are testable on their own.
The interface they implement is described in docs/navigation_interface.md.
"""

import collections
import json

# Cancel targets that mean "the running goal and everything queued".
CANCEL_ALL = ("", "all", "*")


class GoalCancelled(Exception):
    """Raised inside the drive loop when the running goal has been cancelled."""


def parse_request(text):
    """``(goal_text, goal_id)`` from a ``goto_name`` message.

    Plain text is the goal itself (``"C2@90"``, ``"pickup"``, ``"1.2,0.5,90"``)
    with no id. A JSON object carries the goal and an optional id:
    ``{"goal": "pickup", "id": "job-17"}``. The id is returned as a string.
    """
    stripped = text.strip()
    if not stripped.startswith("{"):
        return text, None
    try:
        data = json.loads(stripped)
    except ValueError as error:
        raise ValueError(f"goal message looks like JSON but does not parse: {error}") from None
    if not isinstance(data, dict):
        raise ValueError("goal message JSON must be an object")
    goal = data.get("goal")
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError('goal message JSON needs a non-empty "goal" string')
    goal_id = data.get("id")
    if goal_id is not None:
        if isinstance(goal_id, bool) or not isinstance(goal_id, (str, int, float)):
            raise ValueError('"id" must be a string or a number')
        goal_id = str(goal_id).strip() or None
    return goal, goal_id


def _matches(goal, target):
    key = target.strip().casefold()
    if goal.id is not None and goal.id.casefold() == key:
        return True
    if isinstance(goal.request, str) and goal.request.strip().casefold() == key:
        return True
    return goal.name.casefold() == key


class GoalQueue:
    """Pending goals in order, plus the one being driven."""

    def __init__(self):
        self.pending = collections.deque()
        self.current = None
        self.cancel_current = False

    def __len__(self):
        return len(self.pending)

    def ahead(self):
        """Goals that would run before one pushed now."""
        return len(self.pending) + (self.current is not None)

    def active_ids(self):
        goals = list(self.pending) + ([self.current] if self.current is not None else [])
        return {goal.id for goal in goals if goal.id is not None}

    def push(self, goal):
        self.pending.append(goal)

    def pop(self):
        """Next goal, which becomes the running one."""
        self.current = self.pending.popleft()
        self.cancel_current = False
        return self.current

    def finish(self):
        """The running goal is over (arrived, failed or cancelled)."""
        self.current = None
        self.cancel_current = False

    def cancel(self, target):
        """Cancel by id, request text or goal name; ``""``/``all``/``*`` cancels every goal.

        Returns ``(queued_goals_removed, running_goal_or_None)``. The running
        goal is only flagged: the drive loop stops it and reports it.
        """
        everything = target.strip().casefold() in CANCEL_ALL
        removed, kept = [], collections.deque()
        for goal in self.pending:
            (removed if everything or _matches(goal, target) else kept).append(goal)
        self.pending = kept
        running = None
        if self.current is not None and (everything or _matches(self.current, target)):
            self.cancel_current = True
            running = self.current
        return removed, running
