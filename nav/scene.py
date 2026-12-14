"""Load a scene file and refuse anything we cannot trust.

Everything past this file may assume the scene is well formed.
"""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from jsonschema import Draft202012Validator

MAX_FILE_BYTES = 1_000_000
MAX_OBSTACLES = 200
MAX_COORDINATE = 1_000_000  # metres; this range also rejects infinity (1e999)
MAX_NAME_LENGTH = 100

Point = tuple[float, float, float]


class SceneError(ValueError):
    """The input is malformed. The message is safe to show to the user."""


# lo, hi :  two opposite corners of the box 
@dataclass(frozen=True)
class Box:
    id: str
    lo: Point 
    hi: Point


@dataclass(frozen=True)
class Scene:
    id: str
    bounds: Box
    start: Point
    goal: Point
    max_altitude: float
    max_distance: float
    clearance: float
    obstacles: tuple[Box, ...]
    preference: str


_NUMBER = {"type": "number", "minimum": -MAX_COORDINATE, "maximum": MAX_COORDINATE}
_POINT = {"type": "array", "items": _NUMBER, "minItems": 3, "maxItems": 3}
_NAME = {"type": "string", "minLength": 1, "maxLength": MAX_NAME_LENGTH}
_CORNERS = {"min": _POINT, "max": _POINT}

SCENE_SCHEMA = {
    "type": "object",
    "required": ["id", "bounds", "start", "goal", "max_altitude", "max_distance",
                 "clearance", "obstacles"],
    "properties": {
        "id": _NAME,
        "bounds": {"type": "object", "required": ["min", "max"], "properties": _CORNERS},
        "start": _POINT,
        "goal": _POINT,
        "max_altitude": _NUMBER,
        "max_distance": {**_NUMBER, "exclusiveMinimum": 0},
        "clearance": {**_NUMBER, "minimum": 0},
        "obstacles": {
            "type": "array",
            "maxItems": MAX_OBSTACLES,
            "items": {"type": "object", "required": ["id", "min", "max"],
                      "properties": {"id": _NAME, **_CORNERS}},
        },
        "preference": {"enum": ["shortest", "clearance"]},
    },
}


def _reject_constant(value: str):
    raise SceneError(f"{value} is not a valid number")


def read_json(path: Path) -> object:
    """Read a JSON file with a size limit. Also used for the session file."""
    try:
        with open(path, "rb") as handle:
            raw = handle.read(MAX_FILE_BYTES + 1)
    except OSError as error:
        raise SceneError(f"cannot read {path.name}: {error.strerror}") from None
    if len(raw) > MAX_FILE_BYTES:
        raise SceneError(f"{path.name} is larger than {MAX_FILE_BYTES} bytes")
    try:
        # Python accepts NaN and Infinity by default; both break comparisons.
        return json.loads(raw, parse_constant=_reject_constant)
    except SceneError:
        # scene error is a type of value error so the next line would otherwise replace its message
        raise
    except (ValueError, RecursionError):
        raise SceneError(f"{path.name} is not valid JSON") from None


def _box(name: str, data: dict, label: str) -> Box:
    """`label` is used in errors, so that free text from the file is never repeated."""
    lo, hi = tuple(map(float, data["min"])), tuple(map(float, data["max"]))
    if any(a > b for a, b in zip(lo, hi)):
        raise SceneError(f"{label}: every 'min' value must be <= its 'max' value")
    return Box(name, lo, hi)


# read then check
def load_scene(path: str | Path) -> Scene:
    return parse_scene(read_json(Path(path)))

def parse_scene(data: object) -> Scene:
    error = next(Draft202012Validator(SCENE_SCHEMA).iter_errors(data), None)
    if error:
        where = "/".join(str(part) for part in error.absolute_path) or "scene"
        # Do not echo the bad value back: it may be huge or contain instructions.
        raise SceneError(f"invalid value at '{where}' (rule: {error.validator})")

    obstacles = tuple(_box(item["id"], item, f"obstacle {index}")
                      for index, item in enumerate(data["obstacles"], start=1))
    if len({box.id for box in obstacles}) != len(obstacles):
        raise SceneError("obstacle ids must be unique")

    # Only the fields named here are copied. Any extra field is dropped.
    scene = Scene(
        id=data["id"],
        bounds=_box("bounds", data["bounds"], "bounds"),
        start=tuple(map(float, data["start"])),
        goal=tuple(map(float, data["goal"])),
        max_altitude=float(data["max_altitude"]),
        max_distance=float(data["max_distance"]),
        clearance=float(data["clearance"]),
        obstacles=obstacles,
        preference=data.get("preference", "shortest"),
    )
    # NaN passes every range rule above, because any comparison with it is False.
    boxes = (scene.bounds, *scene.obstacles)
    numbers = (*scene.start, *scene.goal, scene.max_altitude, scene.max_distance, scene.clearance,
               *(x for box in boxes for x in (*box.lo, *box.hi)))
    if not all(map(math.isfinite, numbers)):
        raise SceneError("every number must be finite")
    return scene


def load_case(folder: str | Path, name: str) -> Scene:
    """Turn 'case B' into <folder>/case_b.json, and nothing outside that folder."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", name):
        raise SceneError("case name may contain only letters, digits, '_' and '-'")
    return load_scene(Path(folder) / f"case_{name.lower()}.json")
