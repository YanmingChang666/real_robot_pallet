import pytest

from wheel_robot_apriltag.nav_queue import GoalQueue, parse_request
from wheel_robot_apriltag.tile_map import Goal


def goal(name, request=None, goal_id=None):
    return Goal(name, 0.0, 0.0, None, request=request if request is not None else name, id=goal_id)


def test_parse_request_plain_text_has_no_id():
    assert parse_request("C2@090") == ("C2@090", None)
    assert parse_request("  pickup ") == ("  pickup ", None)


def test_parse_request_json_with_id():
    assert parse_request('{"goal": "pickup", "id": "job-17"}') == ("pickup", "job-17")
    assert parse_request('{"goal": "C2@90", "id": 17}') == ("C2@90", "17")
    assert parse_request('{"goal": "C2"}') == ("C2", None)
    assert parse_request('{"goal": "C2", "id": "  "}') == ("C2", None)


@pytest.mark.parametrize(
    "text",
    ['{"goal": "C2"', '{"goal": 5}', '{"id": "a"}', '{"goal": ""}', '{"goal": "C2", "id": true}', '{"goal": "C2", "id": [1]}'],
)
def test_parse_request_rejects_bad_json(text):
    with pytest.raises(ValueError):
        parse_request(text)


def test_queue_order_and_ahead():
    q = GoalQueue()
    assert q.ahead() == 0
    q.push(goal("A1"))
    q.push(goal("B1"))
    assert q.ahead() == 2
    assert q.pop().name == "A1"
    assert q.ahead() == 2  # B1 queued, A1 running
    q.finish()
    assert q.ahead() == 1
    assert q.pop().name == "B1"


def test_active_ids_cover_running_and_queued():
    q = GoalQueue()
    q.push(goal("A1", goal_id="a"))
    q.push(goal("B1", goal_id="b"))
    q.push(goal("C1"))
    q.pop()
    assert q.active_ids() == {"a", "b"}
    q.finish()
    assert q.active_ids() == {"b"}


def test_cancel_by_id_request_or_name():
    q = GoalQueue()
    q.push(goal("C2@90", request="c2@090", goal_id="x"))
    q.push(goal("pickup"))
    q.push(goal("park_west_1", goal_id="p"))
    removed, running = q.cancel("X")
    assert [g.name for g in removed] == ["C2@90"] and running is None
    removed, _ = q.cancel("PICKUP")
    assert [g.name for g in removed] == ["pickup"]
    assert [g.name for g in q.pending] == ["park_west_1"]


def test_cancel_matches_request_text_as_sent():
    q = GoalQueue()
    q.push(goal("C2@90", request="C2@090"))
    removed, _ = q.cancel(" c2@090 ")
    assert len(removed) == 1


def test_cancel_running_only_flags_it():
    q = GoalQueue()
    q.push(goal("A1", goal_id="a"))
    q.push(goal("B1", goal_id="b"))
    q.pop()
    removed, running = q.cancel("a")
    assert removed == [] and running.name == "A1"
    assert q.cancel_current and q.current is running
    q.finish()
    assert not q.cancel_current and q.current is None
    assert [g.name for g in q.pending] == ["B1"]


@pytest.mark.parametrize("target", ["", "all", "ALL", "*"])
def test_cancel_all(target):
    q = GoalQueue()
    for name in ("A1", "B1", "C1"):
        q.push(goal(name))
    q.pop()
    removed, running = q.cancel(target)
    assert [g.name for g in removed] == ["B1", "C1"] and running.name == "A1"
    assert len(q) == 0


def test_cancel_unmatched_changes_nothing():
    q = GoalQueue()
    q.push(goal("A1"))
    q.pop()
    q.push(goal("B1"))
    assert q.cancel("Z9") == ([], None)
    assert not q.cancel_current and len(q) == 1


def test_pop_clears_a_stale_cancel_flag():
    q = GoalQueue()
    q.push(goal("A1"))
    q.push(goal("B1"))
    q.pop()
    q.cancel("A1")
    q.pop()  # without finish(): the flag belonged to A1
    assert not q.cancel_current
