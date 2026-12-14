import math
import random
from dataclasses import replace
from pathlib import Path

import pytest

from nav.geometry import point_box_distance, validate_route
from nav.planner import distinct, evaluate, generate, prove_infeasible, rank, select
from nav.scene import Box, Scene, SceneError, load_case
from nav.session import Session, apply_changes, load_session, save_session

DATASETS = Path(__file__).parent.parent / "datasets"
A, B, C = (load_case(DATASETS, name) for name in "abc")


def best(scene, strategies=("around",)):
    candidates = [r for s in strategies for r in generate(scene, s)]
    valid, _ = evaluate(scene, candidates)
    return select(valid, scene.preference)


def make(obstacles=(), **changes):
    scene = replace(A, obstacles=tuple(Box(f"o{i}", lo, hi) for i, (lo, hi) in enumerate(obstacles)))
    return replace(scene, **changes)


def check_independently(scene, routes):
    """A second checker that only samples points, sharing no math with the planner."""
    for route in routes:
        assert route.waypoints[0] == scene.start and route.waypoints[-1] == scene.goal
        length = 0.0
        for a, b in zip(route.waypoints, route.waypoints[1:]):
            length += math.dist(a, b)
            steps = max(1, int(math.dist(a, b) / 0.02))
            for i in range(steps + 1):
                p = tuple(x + (y - x) * i / steps for x, y in zip(a, b))
                assert p[2] <= scene.max_altitude + 1e-6
                for x, lo, hi in zip(p, scene.bounds.lo, scene.bounds.hi):
                    assert lo - 1e-6 <= x <= hi + 1e-6
                for box in scene.obstacles:
                    assert point_box_distance(p, box) >= scene.clearance - 1e-6
        assert length <= scene.max_distance + 1e-6
    for i, one in enumerate(routes):
        for other in routes[i + 1:]:
            assert distinct(one.waypoints, other.waypoints)


@pytest.mark.parametrize("scene", [A, B], ids=["A", "B"])
def test_public_cases_give_three_valid_distinct_routes(scene):
    routes = best(scene)
    assert len(routes) == 3
    check_independently(scene, routes)
    lengths = [r.report.length_m for r in routes]
    assert lengths == sorted(lengths)


def test_case_c_has_no_route_and_it_is_proven():
    assert best(C) == []
    assert prove_infeasible(C)[0] == "WALL_SEPARATES_START_GOAL"


@pytest.mark.parametrize("scene", [A, B], ids=["A", "B"])
def test_no_false_proof_for_public_cases(scene):
    assert prove_infeasible(scene) is None


def test_greatest_clearance_beats_the_shortest_route():
    scene = replace(B, preference="clearance")
    routes = best(scene, ("around", "max_clearance"))
    check_independently(scene, routes)
    assert routes[0].report.min_clearance_m > 2.5
    values = [r.report.min_clearance_m for r in routes]
    assert values == sorted(values, reverse=True)


def test_window_formed_by_four_boxes_is_found():
    wall = [((4, 0, 0), (6, 4, 10)), ((4, 6, 0), (6, 10, 10)),
            ((4, 4, 0), (6, 6, 6)), ((4, 4, 8), (6, 6, 10))]
    scene = make(wall)
    routes = best(scene)
    assert routes
    check_independently(scene, routes)


def test_gap_that_is_only_just_too_narrow_is_proven_closed():
    scene = make([((4, 0, 0), (6, 4.6, 10)), ((4, 5.4, 0), (6, 10, 10))])  # 0.8 m gap, 1.0 needed
    assert best(scene) == []
    assert prove_infeasible(scene)[0] == "WALL_SEPARATES_START_GOAL"


@pytest.mark.parametrize("scene, code", [
    (make([((0, 4, 1), (2, 6, 3))]), "START_OR_GOAL_INVALID"),
    (make(max_altitude=1.0), "START_OR_GOAL_INVALID"),
    (make(max_distance=7.9), "DISTANCE_LIMIT"),
], ids=["start inside box", "start above cap", "too far"])
def test_other_proofs(scene, code):
    assert prove_infeasible(scene)[0] == code


def test_direct_attempt_is_rejected_and_reported():
    valid, rejected = evaluate(A, generate(A, "direct"))
    assert valid == [] and rejected[0].report.failed_checks == ["obstacle_clearance"]


def test_empty_space_still_gives_three_routes():
    scene = make()
    routes = best(scene)
    assert len(routes) == 3 and routes[0].report.length_m == 8
    check_independently(scene, routes)


def test_ranking_tie_break_uses_clearance_then_waypoint_order():
    valid, _ = evaluate(A, [(A.start, (3.5, 7.5, 2.0), (6.5, 7.5, 2.0), A.goal),
                            (A.start, (3.5, 2.5, 2.0), (6.5, 2.5, 2.0), A.goal)])
    assert rank(valid, "shortest")[0].waypoints[1] == (3.5, 2.5, 2.0)  # equal: lowest first


def test_random_scenes_never_produce_an_invalid_route_or_a_false_proof():
    rng = random.Random(11)
    found = proven = 0
    for _ in range(12):
        boxes = []
        for _ in range(rng.randint(1, 4)):
            lo = (rng.uniform(1.5, 7), rng.uniform(0, 8), 0.0)
            boxes.append((lo, tuple(x + rng.uniform(0.5, 4) for x in lo)))
        scene = make(boxes, clearance=rng.choice([0.0, 0.3, 0.5]))
        routes = best(scene)
        proof = prove_infeasible(scene)
        assert not (routes and proof)
        check_independently(scene, routes)
        found += bool(routes)
        proven += bool(proof)
    assert found >= 6  # the planner must actually solve most of them


def test_moved_and_stretched_scene():
    """The same situation elsewhere and at another size: nothing is tied to 0..10."""
    def move(p):
        return tuple(3 * x - 100 for x in p)

    scene = Scene("moved", Box("bounds", move(A.bounds.lo), move(A.bounds.hi)), move(A.start),
                  move(A.goal), 3 * 9 - 100, 90, 1.5,
                  (Box("o", move(A.obstacles[0].lo), move(A.obstacles[0].hi)),), "shortest")
    routes = best(scene)
    assert len(routes) == 3
    for route in routes:
        assert validate_route(scene, route.waypoints).valid


# ---------------------------------------------------------------- constraints and session

def test_case_change_replaces_only_obstacles():
    changed = apply_changes(replace(A, clearance=0.7, max_distance=25.0),
                            {"use_case": "B", "max_altitude": 4}, DATASETS)
    assert [o.id for o in changed.obstacles] == ["O1", "O2"]
    assert (changed.max_altitude, changed.clearance, changed.max_distance) == (4, 0.7, 25)


@pytest.mark.parametrize("changes", [
    {"clearance": -1},
    {"clearance": "0"},
    {"max_distance": float("nan")},
    {"max_distance": float("inf")},
    {"start": [0, 0, 0]},
    {"remove_obstacle_ids": ["nope"]},
    {"remove_obstacle_ids": "O1"},
    {"add_obstacles": [{"id": "O1", "min": [0, 0, 0], "max": [1, 1, 1]}]},
    {"use_case": "../secret"},
    {"use_case": "zzz"},
])
def test_bad_changes_are_refused(changes):
    with pytest.raises(SceneError):
        apply_changes(A, changes, DATASETS)


def test_session_round_trip(tmp_path):
    path = tmp_path / "session.json"
    saved = Session(replace(B, max_altitude=3.0), [(B.start, B.goal)], [{"request": "x"}])
    save_session(path, saved)
    assert load_session(path) == saved


@pytest.mark.parametrize("text", ["[]", "{}", '{"scene": {}}', "nonsense"])
def test_broken_session_is_refused(tmp_path, text):
    path = tmp_path / "session.json"
    path.write_text(text)
    with pytest.raises(SceneError):
        load_session(path)


def test_many_obstacles_do_not_hide_the_wide_detours():
    """With many boxes the node limit applies; far-away turning points must survive it."""
    rng = random.Random(1)
    corners = [(rng.uniform(1.6, 8), rng.uniform(0, 9.5), rng.uniform(0, 8)) for _ in range(80)]
    scene = make([(lo, tuple(x + 0.3 for x in lo)) for lo in corners], clearance=0.1)
    routes = best(scene)
    assert len(routes) == 3
    check_independently(scene, routes)


@pytest.mark.parametrize("limit", [9.95, 9.90])
def test_route_is_found_when_the_distance_limit_is_tight(limit):
    """Going round O1 takes at least about 9.87 m; corner points alone give 10.07 m."""
    scene = replace(A, max_distance=limit)
    routes = best(scene)
    assert routes
    check_independently(scene, routes)


def test_shortest_route_is_close_to_the_true_shortest():
    assert 9.869 <= best(A)[0].report.length_m < 9.91


def test_huge_number_in_session_is_an_input_error(tmp_path):
    path = tmp_path / "session.json"
    save_session(path, Session(A))
    path.write_text(path.read_text().replace('"routes": []', '"routes": [[[1' + "0" * 400 + ', 0, 0]]]'))
    with pytest.raises(SceneError):
        load_session(path)
