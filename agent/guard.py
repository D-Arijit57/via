"""Stop the model from making a flight less safe unless the user asked for it."""

import re

from nav.scene import Scene

# A number, with an optional length unit. Digits inside names such as O1 are ignored.
_NUMBER = re.compile(r"(?<![A-Za-z_\d.])(\d+(?:\.\d+)?|\.\d+)\s*(mm|cm|km)?(?![\d])", re.IGNORECASE)
_UNIT = {"": 1.0, "mm": 0.001, "cm": 0.01, "km": 1000.0}


def numbers_in(request: str) -> list[float]:
    return [float(value) * _UNIT[unit.lower()] for value, unit in _NUMBER.findall(request)]


def mentions_case(request: str, name: str) -> bool:
    return bool(re.search(rf"case[\s_-]*{re.escape(name)}(?![A-Za-z0-9])", request, re.IGNORECASE))


def unasked_loosening(before: Scene, after: Scene, changes: dict, request: str) -> list[str]:
    """Reasons to refuse a change. An empty list means it is allowed."""
    asked = numbers_in(request)
    text = request.lower()
    problems = []

    # (name, old value, new value, is the new value LESS safe?)
    limits = [("clearance", before.clearance, after.clearance, after.clearance < before.clearance),
              ("max_altitude", before.max_altitude, after.max_altitude,
               after.max_altitude > before.max_altitude),
              ("max_distance", before.max_distance, after.max_distance,
               after.max_distance > before.max_distance)]
    for name, old, new, less_safe in limits:
        if less_safe and not any(abs(new - value) <= 1e-9 for value in asked):
            problems.append(f"{name} {old} -> {new} is less safe and {new} is not in the request")

    if "use_case" in changes:
        if not mentions_case(request, str(changes["use_case"])):
            problems.append("the request does not mention that case")
    else:
        kept = {box.id for box in after.obstacles}
        removed = [box.id for box in before.obstacles if box.id not in kept]
        if removed and "obstacle" not in text and not all(name.lower() in text for name in removed):
            problems.append("the request does not ask to remove those obstacles")
    return problems
