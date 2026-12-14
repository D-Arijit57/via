"""Distances and route validation. The only place that decides whether a route is valid."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from nav.scene import Box, Point, Scene

TOL = 1e-6  # metres, from the assignment: touching a limit exactly is valid
MAX_WAYPOINTS = 30


def point_box_distance(point: Point, box: Box) -> float:
    """Straight-line distance from a point to the nearest part of a box (0 if inside)."""
    return math.hypot(*(max(lo - x, 0.0, x - hi) for x, lo, hi in zip(point, box.lo, box.hi)))


def segment_box_distance(a: Point, b: Point, box: Box) -> float:
    """Exact smallest distance between the segment a-b and a box.

    A point on the segment is a + t * (b - a), with t from 0 to 1. We cut that
    range wherever the segment crosses the plane of a box face. Inside one piece,
    each axis stays below, inside or above the box, so the squared distance is a
    simple quadratic in t and its lowest point has a formula.
    """
    step = [end - start for start, end in zip(a, b)]
    cuts = {0.0, 1.0}
    for start, move, lo, hi in zip(a, step, box.lo, box.hi):
        if move:
            cuts.update(t for face in (lo, hi) if 0.0 < (t := (face - start) / move) < 1.0)

    def point_at(t: float) -> Point:
        return tuple(start + t * move for start, move in zip(a, step))

    ordered = sorted(cuts)
    best = min(point_box_distance(point_at(t), box) for t in ordered)
    for left, right in zip(ordered, ordered[1:]):
        middle = point_at((left + right) / 2)
        top = bottom = 0.0
        for x, start, move, lo, hi in zip(middle, a, step, box.lo, box.hi):
            if x < lo:
                offset, slope = lo - start, -move  # gap on this axis = offset + slope * t
            elif x > hi:
                offset, slope = start - hi, move
            else:
                continue  # inside on this axis: no gap
            top -= offset * slope
            bottom += slope * slope
        if bottom:
            t = min(max(top / bottom, left), right)
            best = min(best, point_box_distance(point_at(t), box))
    return best


def passes_through(a: Point, b: Point, box: Box) -> bool:
    """True if the segment goes inside the box, not merely touches its surface.

    Needed for clearance 0: the distance inside a box is 0, so the distance rule
    alone would allow flying through it.
    """
    enter, leave = 0.0, 1.0
    for start, end, lo, hi in zip(a, b, box.lo, box.hi):
        lo, hi, move = lo + TOL, hi - TOL, end - start
        if lo >= hi:
            return False  # a flat box has no inside
        if not move:
            if not lo < start < hi:
                return False
            continue
        first, second = sorted(((lo - start) / move, (hi - start) / move))
        enter, leave = max(enter, first), min(leave, second)
    return enter < leave


@dataclass(frozen=True)
class Report:
    obstacle_clearance: bool
    bounds: bool
    altitude: bool
    distance: bool
    length_m: float  # not rounded; rounding happens only when writing the result
    min_clearance_m: float

    @property
    def failed_checks(self) -> list[str]:
        return [name for name in ("obstacle_clearance", "bounds", "altitude", "distance")
                if not getattr(self, name)]

    @property
    def valid(self) -> bool:
        return not self.failed_checks


def validate_route(scene: Scene, waypoints: Sequence[Point]) -> Report:
    """Check a whole route. Raises ValueError if it is not even shaped like a route."""
    if not 2 <= len(waypoints) <= MAX_WAYPOINTS:
        raise ValueError(f"a route needs 2 to {MAX_WAYPOINTS} waypoints")
    if any(len(p) != 3 or not all(map(math.isfinite, p)) for p in waypoints):
        raise ValueError("every waypoint needs 3 finite numbers")
    if tuple(waypoints[0]) != scene.start or tuple(waypoints[-1]) != scene.goal:
        raise ValueError("a route must begin at the start and end at the goal")

    segments = list(zip(waypoints, waypoints[1:]))
    length = math.fsum(math.dist(a, b) for a, b in segments)

    # With no obstacles there is nothing to measure; report the size of the space.
    nearest = min((segment_box_distance(a, b, box) for a, b in segments for box in scene.obstacles),
                  default=None)
    clear = nearest is None or (
        nearest >= scene.clearance - TOL
        and not any(passes_through(a, b, box) for a, b in segments for box in scene.obstacles))

    # Bounds and altitude are flat limits: if both ends of a straight segment obey
    # them, every point between does too. So checking waypoints is enough here.
    inside = all(lo - TOL <= x <= hi + TOL
                 for p in waypoints
                 for x, lo, hi in zip(p, scene.bounds.lo, scene.bounds.hi))

    return Report(
        obstacle_clearance=clear,
        bounds=inside,
        altitude=all(p[2] <= scene.max_altitude + TOL for p in waypoints),
        distance=length <= scene.max_distance + TOL,
        length_m=length,
        min_clearance_m=nearest if nearest is not None else math.dist(scene.bounds.lo, scene.bounds.hi),
    )
