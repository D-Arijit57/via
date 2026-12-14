"""Apply a user's constraint changes, and remember them between runs."""

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from nav.scene import Scene, SceneError, load_case, parse_scene, read_json

MAX_HISTORY = 20
MAX_STORED_ROUTES = 10
NUMBER_CHANGES = ("max_altitude", "max_distance", "clearance")
CHANGE_KEYS = (*NUMBER_CHANGES, "preference", "use_case", "add_obstacles", "remove_obstacle_ids")


def to_dict(scene: Scene) -> dict:
    def box(b):
        return {"min": list(b.lo), "max": list(b.hi)}

    return {
        "id": scene.id, "bounds": box(scene.bounds),
        "start": list(scene.start), "goal": list(scene.goal),
        "max_altitude": scene.max_altitude, "max_distance": scene.max_distance,
        "clearance": scene.clearance, "preference": scene.preference,
        "obstacles": [{"id": o.id, **box(o)} for o in scene.obstacles],
    }


def apply_changes(scene: Scene, changes: dict, case_folder: Path) -> Scene:
    """Return a new scene with only the requested values changed.

    Either every change is applied or none. The new scene goes through the same
    checks as a scene file, so a change cannot smuggle in an invalid value.
    """
    unknown = set(changes) - set(CHANGE_KEYS)
    if unknown:
        raise SceneError(f"unknown change; allowed: {', '.join(CHANGE_KEYS)}")
    data = to_dict(scene)

    if "use_case" in changes:
        # Only the obstacles come from that case. All other limits are kept.
        if not isinstance(changes["use_case"], str):
            raise SceneError("use_case must be text")
        other = to_dict(load_case(case_folder, changes["use_case"]))
        data["id"], data["obstacles"] = other["id"], other["obstacles"]

    remove = changes.get("remove_obstacle_ids", [])
    add = changes.get("add_obstacles", [])
    if not isinstance(remove, list) or not isinstance(add, list):
        raise SceneError("add_obstacles and remove_obstacle_ids must be lists")
    present = [o["id"] for o in data["obstacles"]]
    if any(name not in present for name in remove):
        raise SceneError("cannot remove an obstacle that does not exist")
    data["obstacles"] = [o for o in data["obstacles"] if o["id"] not in remove] + add

    for key in (*NUMBER_CHANGES, "preference"):
        if key in changes:
            data[key] = changes[key]
    return parse_scene(data)


def describe_changes(before: Scene, after: Scene) -> list[str]:
    """Plain sentences for the log and the explanation. Computed, not taken from the model."""
    notes = [f"{key} changed from {getattr(before, key)} to {getattr(after, key)}"
             for key in (*NUMBER_CHANGES, "preference")
             if getattr(before, key) != getattr(after, key)]
    old, new = set(before.obstacles), set(after.obstacles)
    if old != new:
        notes.append(f"obstacles changed: {len(new - old)} added, {len(old - new)} removed")
    return notes


@dataclass
class Session:
    scene: Scene
    routes: list = field(default_factory=list)   # waypoints of routes found earlier
    history: list = field(default_factory=list)  # one short record per request


def load_session(path: Path) -> Session:
    """The session file is input like any other, so it is checked again."""
    data = read_json(path)
    if not isinstance(data, dict):
        raise SceneError("session file is not a session")
    routes, history = data.get("routes", []), data.get("history", [])
    if not isinstance(routes, list) or not isinstance(history, list):
        raise SceneError("session file is not a session")
    try:
        routes = [tuple(tuple(float(x) for x in point) for point in route)
                  for route in routes[:MAX_STORED_ROUTES]]
    except (TypeError, ValueError, OverflowError):
        raise SceneError("session file holds a broken route") from None
    return Session(parse_scene(data.get("scene")), routes, history[-MAX_HISTORY:])


def write_json(path: Path, data: dict) -> None:
    """Write to a temporary file first, so a crash cannot leave half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            json.dump(data, out, indent=2, allow_nan=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def save_session(path: Path, session: Session) -> None:
    write_json(path, {
        "scene": to_dict(session.scene),
        "routes": session.routes[:MAX_STORED_ROUTES],
        "history": session.history[-MAX_HISTORY:],
    })
