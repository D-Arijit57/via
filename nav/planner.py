"""Find candidate routes, keep the valid ones, pick up to three, or prove none exist.

Method: place candidate turning points around the obstacles, join any two that
have a safe straight line between them, and search that network for short paths.
"""

import itertools
import math
from collections import deque
from dataclasses import dataclass
from functools import cmp_to_key

from nav.geometry import (MAX_WAYPOINTS, TOL, Report, passes_through, point_box_distance,
                          segment_box_distance, validate_route)
from nav.scene import Point, Scene

STRATEGIES = ("direct", "around", "max_clearance")
MAX_NODES = 600          # turning points in one search; fewer when there are many obstacles
MIN_NODES = 250
DEFAULT_SPREAD = 2.0     # how far to each side extra turning points are placed
DISTINCT_M = 1.5         # from the assignment
DISTINCT_BUFFER = 0.05   # the assignment says to aim clearly above 1.5 m
SAMPLE_STEP = 0.02       # from the assignment
TIE_M = 0.001            # from the assignment
MAX_REJECTED = 5
TIGHTEN_ROUTES = 40      # how many of the shortest candidates get pulled tight
TIGHTEN_TOL = 1e-9       # much stricter than TOL, so tightening never spends the allowance
MAX_PROOF_CELLS = 120_000

Waypoints = tuple[Point, ...]


@dataclass(frozen=True)
class Route:
    waypoints: Waypoints
    report: Report


# ---------------------------------------------------------------- the network

def _ceiling(scene: Scene) -> float:
    return min(scene.bounds.hi[2], scene.max_altitude)


def _is_safe_point(scene: Scene, p: Point, level: float) -> bool:
    return all(point_box_distance(p, box) >= level - TOL
               and not passes_through(p, p, box) for box in scene.obstacles)


def _is_safe_segment(scene: Scene, a: Point, b: Point, level: float, tol: float = TOL) -> bool:
    low, high = tuple(map(min, a, b)), tuple(map(max, a, b))
    for box in scene.obstacles:
        # Cheap test first: the segment's own bounding box is already far enough.
        if (low[0] - box.hi[0] >= level or box.lo[0] - high[0] >= level
                or low[1] - box.hi[1] >= level or box.lo[1] - high[1] >= level
                or low[2] - box.hi[2] >= level or box.lo[2] - high[2] >= level):
            continue
        if segment_box_distance(a, b, box) < level - tol or passes_through(a, b, box):
            return False
    return True


def _nodes(scene: Scene, level: float, spread: float) -> list[Point]:
    """Start (index 0), goal (index 1), then safe turning points."""
    low = scene.bounds.lo
    high = (scene.bounds.hi[0], scene.bounds.hi[1], _ceiling(scene))
    if high[2] < low[2]:
        return [scene.start, scene.goal]

    def clip(value: float, k: int) -> float:
        return round(min(max(value, low[k]), high[k]), 9)

    def faces(box, k):
        return {clip(box.lo[k] - level, k), clip(box.hi[k] + level, k),
                clip((box.lo[k] + box.hi[k]) / 2, k)}

    ends = []
    for k in range(3):
        middle = (scene.start[k] + scene.goal[k]) / 2
        ends.append({clip(v, k) for v in
                     (scene.start[k], scene.goal[k], middle, middle - spread, middle + spread)})

    def detour(p: Point) -> float:
        return math.dist(scene.start, p) + math.dist(p, scene.goal)

    def safe_points(points) -> list[Point]:
        return [p for p in sorted(points, key=lambda p: (detour(p), p))
                if p not in (scene.start, scene.goal) and _is_safe_point(scene, p, level)]

    wide = [ends[k] | {clip(low[k], k), clip(high[k], k)} for k in range(3)]
    limit = max(MIN_NODES, min(MAX_NODES, 40_000 // max(1, len(scene.obstacles))))

    # Few obstacles: combine all interesting x, y and z values. This also finds
    # openings formed by several boxes together.
    axes = [wide[k].union(*(faces(box, k) for box in scene.obstacles)) for k in range(3)]
    if math.prod(map(len, axes)) <= limit:
        return [scene.start, scene.goal, *safe_points(set(itertools.product(*axes)))]

    # Many obstacles: the wide points first, so that long detours are never cut off.
    skeleton = set(itertools.product(*wide))
    near = set()
    for box in scene.obstacles:
        near.update(itertools.product(*(faces(box, k) | ends[k] for k in range(3))))
    kept = safe_points(skeleton)[:limit]
    kept += safe_points(near - skeleton)[:limit - len(kept)]
    return [scene.start, scene.goal, *kept]


def _shortest_paths(scene: Scene, nodes: list[Point], source: int, level: float, safe: dict,
                    target: int | None = None):
    """Dijkstra's algorithm. Safety of a line is tested only when it could help.

    With a target, it looks towards the target first and stops there (A* search).
    """
    ahead = [math.dist(p, nodes[target]) for p in nodes] if target is not None else [0.0] * len(nodes)
    distance = [math.inf] * len(nodes)
    previous = [None] * len(nodes)
    distance[source] = 0.0
    unvisited = set(range(len(nodes)))
    while unvisited:
        here = min(unvisited, key=lambda i: (distance[i] + ahead[i], i))
        if distance[here] == math.inf or here == target:
            break
        unvisited.remove(here)
        for other in unvisited:
            through = distance[here] + math.dist(nodes[here], nodes[other])
            if through >= distance[other]:
                continue
            key = (here, other) if here < other else (other, here)
            if key not in safe:
                safe[key] = _is_safe_segment(scene, nodes[key[0]], nodes[key[1]], level)
            if safe[key]:
                distance[other], previous[other] = through, here
    return distance, previous


def _trace(previous: list, node: int) -> list[int]:
    path = [node]
    while previous[path[-1]] is not None:
        path.append(previous[path[-1]])
    return path[::-1]


def _tidy(scene: Scene, points: list[Point], level: float) -> Waypoints:
    """Drop points that lie on a straight line; shorten if over the waypoint limit."""
    kept = [points[0]]
    for current, following in zip(points[1:], points[2:]):
        if math.dist(kept[-1], current) + math.dist(current, following) \
                - math.dist(kept[-1], following) > 1e-9:
            kept.append(current)
    kept.append(points[-1])

    if len(kept) > MAX_WAYPOINTS:
        short, i = [kept[0]], 0
        while i < len(kept) - 1:
            i = next((j for j in range(len(kept) - 1, i + 1, -1)
                      if _is_safe_segment(scene, kept[i], kept[j], level)), i + 1)
            short.append(kept[i])
        kept = short
    return tuple(kept)


def _length(route) -> float:
    return math.fsum(map(math.dist, route, route[1:]))


def _closest_on_segment(p: Point, a: Point, b: Point) -> Point:
    step = [y - x for x, y in zip(a, b)]
    squared = sum(s * s for s in step)
    t = 0.0 if not squared else min(max(sum((q - x) * s for q, x, s in zip(p, a, step)) / squared, 0), 1)
    return tuple(x + t * s for x, s in zip(a, step))


def _tighten(scene: Scene, route: Waypoints, level: float) -> Waypoints:
    """Shorten a route like pulling a string: move each turn while both sides stay safe.

    Turning points start on box corner offsets, which leaves some slack. Every move
    below goes to a place that cannot make the route longer.
    """
    points = list(route)
    for _ in range(20):
        before_sweep = _length(points)
        for i in range(1, len(points) - 1):
            back, ahead = points[i - 1], points[i + 1]
            for aim in (ahead, back, _closest_on_segment(points[i], back, ahead)):
                here, low, high = points[i], 0.0, 1.0
                for _ in range(25):  # how far towards `aim` can we safely go?
                    share = (low + high) / 2
                    moved = tuple(round(x + (y - x) * share, 9) for x, y in zip(here, aim))
                    if (_is_safe_segment(scene, back, moved, level, TIGHTEN_TOL)
                            and _is_safe_segment(scene, moved, ahead, level, TIGHTEN_TOL)):
                        points[i], low = moved, share
                    else:
                        high = share
        points = list(_tidy(scene, points, level))
        if before_sweep - _length(points) < 1e-6:
            break
    return tuple(points)


def _via_routes(scene: Scene, level: float, spread: float) -> list[Waypoints]:
    """For every turning point, the shortest safe route that goes through it."""
    nodes = _nodes(scene, level, spread)
    safe: dict = {}
    _, from_start = _shortest_paths(scene, nodes, 0, level, safe)
    _, from_goal = _shortest_paths(scene, nodes, 1, level, safe)

    routes = {}
    for via in range(len(nodes)):
        first, second = _trace(from_start, via), _trace(from_goal, via)[::-1]
        path = first + second[1:]
        if path[0] != 0 or path[-1] != 1 or len(set(path)) != len(path):
            continue  # not reachable, or the path doubles back on itself
        routes[_tidy(scene, [nodes[i] for i in path], level)] = None
    # Keep the loose routes too: they are what gives wider, clearly different choices.
    tight = (_tighten(scene, r, level) for r in sorted(routes, key=_length)[:TIGHTEN_ROUTES])
    routes.update(dict.fromkeys(tight))
    return list(routes)


def _widest_level(scene: Scene, spread: float) -> float:
    """The largest clearance (at least the required one) for which a route is still found."""
    ends = [point_box_distance(p, box) for p in (scene.start, scene.goal) for box in scene.obstacles]
    if not ends:
        return scene.clearance

    def reachable(level: float) -> bool:
        nodes = _nodes(scene, level, spread)
        distance, previous = _shortest_paths(scene, nodes, 0, level, {}, target=1)
        if distance[1] == math.inf:
            return False
        if distance[1] <= scene.max_distance + TOL:
            return True
        path = _tidy(scene, [nodes[i] for i in _trace(previous, 1)], level)
        return _length(_tighten(scene, path, level)) <= scene.max_distance + TOL

    low, high = scene.clearance, min(ends)  # a route cannot be clearer than its own ends
    if high <= low:
        return low
    if reachable(high):
        return high
    for _ in range(9):  # each step halves the range
        middle = (low + high) / 2
        low, high = (middle, high) if reachable(middle) else (low, middle)
    return low


def generate(scene: Scene, strategy: str, margin: float = 0.0) -> list[Waypoints]:
    """One planning attempt. `margin` is extra room to keep, on top of the clearance."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {', '.join(STRATEGIES)}")
    if not (math.isfinite(margin) and margin >= 0):
        raise ValueError("margin must be a number of 0 or more")
    if strategy == "direct":
        return [(scene.start, scene.goal)]
    spread = margin or DEFAULT_SPREAD
    if strategy == "around":
        return _via_routes(scene, scene.clearance + margin, spread)
    widest = _widest_level(scene, spread)
    levels = dict.fromkeys([widest, max(scene.clearance, widest * 0.75)])
    return list(dict.fromkeys(r for level in levels for r in _via_routes(scene, level, spread)))


# ---------------------------------------------------------------- judging

def evaluate(scene: Scene, candidates: list[Waypoints]) -> tuple[list[Route], list[Route]]:
    """Validate every candidate. Returns (valid routes, a few rejected examples)."""
    valid, rejected = [], []
    for waypoints in candidates:
        report = validate_route(scene, waypoints)
        if report.valid:
            valid.append(Route(tuple(waypoints), report))
        elif len(rejected) < MAX_REJECTED:
            rejected.append(Route(tuple(waypoints), report))
    return valid, rejected


def rank(routes: list[Route], preference: str) -> list[Route]:
    def compare(a: Route, b: Route) -> int:
        length = a.report.length_m - b.report.length_m
        wider = b.report.min_clearance_m - a.report.min_clearance_m
        first, second = (length, wider) if preference == "shortest" else (wider, length)
        for difference in (first, second):
            if abs(difference) > TIE_M:
                return -1 if difference < 0 else 1
        ka = (len(a.waypoints), a.waypoints)
        kb = (len(b.waypoints), b.waypoints)
        return (ka > kb) - (ka < kb)

    return sorted(routes, key=cmp_to_key(compare))


def _samples(route: Waypoints):
    for a, b in zip(route, route[1:]):
        steps = max(1, math.ceil(math.dist(a, b) / SAMPLE_STEP))
        for i in range(steps + 1):
            yield tuple(x + (y - x) * i / steps for x, y in zip(a, b))


def _to_segment(p: Point, a: Point, b: Point) -> float:
    step = [y - x for x, y in zip(a, b)]
    squared = sum(s * s for s in step)
    t = 0.0 if not squared else min(max(sum((q - x) * s for q, x, s in zip(p, a, step)) / squared, 0), 1)
    return math.dist(p, [x + t * s for x, s in zip(a, step)])


def _strays_from(one: Waypoints, other: Waypoints) -> bool:
    segments = list(zip(other, other[1:]))
    return any(all(_to_segment(p, a, b) >= DISTINCT_M + DISTINCT_BUFFER for a, b in segments)
               for p in _samples(one))


def distinct(a: Waypoints, b: Waypoints) -> bool:
    # Required in BOTH directions: the stricter reading of the assignment.
    return _strays_from(a, b) and _strays_from(b, a)


def select(routes: list[Route], preference: str, limit: int = 3) -> list[Route]:
    """The best route, then further routes that are distinct from those chosen."""
    ordered = rank(routes, preference)
    chosen: list[Route] = []
    for route in ordered:
        if all(distinct(route.waypoints, other.waypoints) for other in chosen):
            chosen.append(route)
            if len(chosen) == limit:
                return chosen
    if len(chosen) == 2:  # the second pick may have blocked two others
        pool = [r for r in ordered[1:80] if distinct(r.waypoints, ordered[0].waypoints)]
        for one, two in itertools.combinations(pool, 2):
            if distinct(one.waypoints, two.waypoints):
                return [ordered[0], one, two]
    return chosen


# ---------------------------------------------------------------- proving there is no route

def prove_infeasible(scene: Scene) -> tuple[str, str] | None:
    """(code, reason) if NO valid route can exist, otherwise None (which means "unknown")."""
    for name, point in (("start", scene.start), ("goal", scene.goal)):
        inside = all(lo - TOL <= x <= hi + TOL
                     for x, lo, hi in zip(point, scene.bounds.lo, scene.bounds.hi))
        if not (inside and point[2] <= scene.max_altitude + TOL
                and _is_safe_point(scene, point, scene.clearance)):
            return "START_OR_GOAL_INVALID", f"The {name} point itself breaks a constraint."
    straight = math.dist(scene.start, scene.goal)
    if straight > scene.max_distance + TOL:
        return "DISTANCE_LIMIT", (f"Even the straight line is {straight:.3f} m, more than the "
                                  f"limit of {scene.max_distance:.3f} m.")
    if _disconnected(scene):
        return "WALL_SEPARATES_START_GOAL", (
            "Obstacles, enlarged by the clearance, separate start from goal everywhere "
            "inside the bounds and below the altitude limit.")
    return None


def _disconnected(scene: Scene) -> bool:
    """Cut the space into small cells and pour outwards from the start.

    A cell is closed only if EVERY point in it is forbidden. So a real route could
    only pass through open, touching cells. If the goal cannot be reached that way,
    no route exists. Coarse cells can only make us miss a proof, never invent one.
    """
    low = scene.bounds.lo
    high = (scene.bounds.hi[0], scene.bounds.hi[1], _ceiling(scene) + TOL)
    extent = [h - l for l, h in zip(low, high)]
    size = max(extent) / 40 or 1.0
    while math.prod(max(1, math.ceil(e / size)) for e in extent) > MAX_PROOF_CELLS:
        size *= 1.25
    count = [max(1, math.ceil(e / size)) for e in extent]
    width = [e / n for e, n in zip(extent, count)]

    def cell_of(p: Point) -> tuple[int, ...]:
        return tuple(min(n - 1, max(0, int((x - l) / w))) if w else 0
                     for x, l, w, n in zip(p, low, width, count))

    closed = set()
    for box in scene.obstacles:
        first = cell_of([x - scene.clearance for x in box.lo])
        last = cell_of([x + scene.clearance for x in box.hi])
        for cell in itertools.product(*(range(a, b + 1) for a, b in zip(first, last))):
            lo = [l + i * w for i, l, w in zip(cell, low, width)]
            hi = [x + w for x, w in zip(lo, width)]
            # Distance from the box to the farthest point of the cell.
            farthest = math.hypot(*(max(b_lo - c_lo, c_hi - b_hi, 0.0)
                                    for c_lo, c_hi, b_lo, b_hi in zip(lo, hi, box.lo, box.hi)))
            entirely_inside = all(c_lo > b_lo + TOL and c_hi < b_hi - TOL
                                  for c_lo, c_hi, b_lo, b_hi in zip(lo, hi, box.lo, box.hi))
            if farthest < scene.clearance - 2 * TOL or entirely_inside:
                closed.add(cell)

    start, goal = cell_of(scene.start), cell_of(scene.goal)
    seen, queue = {start}, deque([start])
    neighbours = [d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)]
    while queue:
        cell = queue.popleft()
        if cell == goal:
            return False
        for step in neighbours:
            next_cell = tuple(c + s for c, s in zip(cell, step))
            if (next_cell not in seen and next_cell not in closed
                    and all(0 <= i < n for i, n in zip(next_cell, count))):
                seen.add(next_cell)
                queue.append(next_cell)
    return True
