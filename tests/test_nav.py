import json
import math
import random
from dataclasses import replace
from pathlib import Path

import pytest

from nav.geometry import passes_through, point_box_distance, segment_box_distance, validate_route
from nav.scene import Box, load_case

ROOT = Path(__file__).parent.parent
A = load_case(ROOT / "datasets", "a")
B = load_case(ROOT / "datasets", "b")
CUBE = Box("cube", (0, 0, 0), (1, 1, 1))


def route(scene, *middle):
    return [scene.start, *middle, scene.goal]


@pytest.mark.parametrize("point, expected", [
    ((0.5, 0.5, 0.5), 0),            # inside
    ((0.5, 0.5, 3), 2),              # beyond a face
    ((4, 5, 0.5), 5),                # beyond an edge (3-4-5 triangle)
    ((2, 2, 2), math.sqrt(3)),       # beyond a corner
])
def test_point_distance(point, expected):
    assert point_box_distance(point, CUBE) == pytest.approx(expected)


def test_closest_point_can_be_in_the_middle_of_a_segment():
    # Both ends are over 1 m from the cube; the middle passes much closer.
    a, b = (3, 0, 0.5), (0, 3, 0.5)
    assert point_box_distance(a, CUBE) == 2 and point_box_distance(b, CUBE) == 2
    assert segment_box_distance(a, b, CUBE) == pytest.approx(math.sqrt(2) / 2)


def test_exact_distance_agrees_with_dense_sampling():
    """A second, slow and simple method must give the same answers on random input."""
    rng = random.Random(7)
    steps = 2000
    for _ in range(300):
        pick = lambda: tuple(rng.uniform(-5, 5) for _ in range(3))
        p, q, a, b = pick(), pick(), pick(), pick()
        box = Box("r", tuple(map(min, p, q)), tuple(map(max, p, q)))
        sampled = min(point_box_distance(tuple(x + (y - x) * i / steps for x, y in zip(a, b)), box)
                      for i in range(steps + 1))
        exact = segment_box_distance(a, b, box)
        assert exact <= sampled + 1e-9
        assert sampled - exact <= math.dist(a, b) / steps


def test_sample_result_is_reproduced():
    sample = json.loads((ROOT / "examples" / "sample_result_case_a.json").read_text())
    for expected in sample["routes"]:
        report = validate_route(A, [tuple(map(float, p)) for p in expected["waypoints"]])
        assert report.valid
        assert report.length_m == pytest.approx(expected["length_m"], abs=0.0006)
        assert report.min_clearance_m == pytest.approx(expected["min_clearance_m"], abs=0.0006)


def test_straight_line_fails_although_both_ends_are_safe():
    report = validate_route(A, route(A))
    assert report.failed_checks == ["obstacle_clearance"]
    assert report.min_clearance_m == 0


def test_case_b_narrow_gap_is_valid():
    """O1 and O2 are exactly 1 m apart, so y = 2.5 touches the 0.5 m clearance of both."""
    report = validate_route(B, route(B, (3.5, 2.5, 2), (6.5, 2.5, 2)))
    assert report.valid
    assert report.min_clearance_m == pytest.approx(0.5)


@pytest.mark.parametrize("shortfall, valid", [(0, True), (5e-7, True), (2e-6, False)])
def test_clearance_tolerance(shortfall, valid):
    y = 7.5 - shortfall  # O1 ends at y = 7 and the clearance is 0.5
    assert validate_route(A, route(A, (3.4, y, 2), (6.6, y, 2))).obstacle_clearance is valid


def test_each_limit_is_inclusive():
    waypoints = route(A, (3.4, 10, 9), (6.6, 10, 9))  # on the bounds and the altitude cap
    length = validate_route(A, waypoints).length_m
    assert validate_route(replace(A, max_distance=length), waypoints).valid
    assert validate_route(replace(A, max_distance=length - 0.01), waypoints).failed_checks == ["distance"]
    assert validate_route(replace(A, max_altitude=8.99), waypoints).failed_checks == ["altitude"]
    assert validate_route(A, route(A, (3.4, 10.01, 9), (6.6, 10.01, 9))).failed_checks == ["bounds"]


def test_clearance_zero_may_touch_but_not_enter():
    free = replace(A, clearance=0.0)
    assert not validate_route(free, route(free)).obstacle_clearance
    assert validate_route(free, route(free, (4, 7, 2), (6, 7, 2))).valid  # slides along a face
    assert not passes_through((4, 7, 2), (6, 7, 2), A.obstacles[0])
    assert passes_through((3, 2, 2), (7, 8, 2), A.obstacles[0])


def test_no_obstacles():
    empty = replace(A, obstacles=(), clearance=100.0)
    report = validate_route(empty, route(empty))
    assert report.valid
    assert report.min_clearance_m == pytest.approx(math.sqrt(300))


@pytest.mark.parametrize("waypoints", [
    [A.start],
    [A.start, (5, 5, 5)],
    [(0, 0, 0), A.goal],
    [A.start, (math.nan, 0, 0), A.goal],
    [A.start, *[(1, 1, 1)] * 29, A.goal],
])
def test_wrongly_shaped_routes_are_refused(waypoints):
    with pytest.raises(ValueError):
        validate_route(A, waypoints)
