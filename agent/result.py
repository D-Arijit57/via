"""Turn the facts of a request into result.json. The model writes none of this."""

import json
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

from agent.tools import MAX_ATTEMPTS, AgentError, Task
from nav.geometry import validate_route
from nav.planner import rank
from nav.session import MAX_HISTORY, MAX_STORED_ROUTES, Session

SCHEMA_PATH = Path(__file__).parent.parent / "schema" / "result.schema.json"
MAX_REJECTED_SHOWN = 5


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    return Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))


def check_schema(result: dict) -> dict:
    problem = next(_validator().iter_errors(result), None)
    if problem:
        raise AgentError("OTHER", f"the result did not match the schema: {problem.message[:200]}")
    return result


def _base(request: str, scene_id: str, attempts: int) -> dict:
    return {"schema_version": "1.0", "scene_id": scene_id, "request": request,
            "attempts": attempts, "max_attempts": MAX_ATTEMPTS}


def error_result(request: str, code: str, message: str, task: Task | None = None) -> dict:
    return {**_base(request, task.scene.id if task else "unknown", task.attempts if task else 0),
            "status": "error", "preference": task.scene.preference if task else None,
            "constraints_applied": None, "routes": [], "recommended_route_id": None,
            "error": {"code": code, "message": message[:500] or code},
            "explanation": f"No routes are reported because of an error: {message[:500]}"}


def build_result(task: Task, notes: tuple[str, ...] = ()) -> dict:
    scene = task.scene
    routes = []
    for number, route in enumerate(task.selected(), start=1):
        report = validate_route(scene, route.waypoints)  # last gate: check again before writing
        if not report.valid:
            raise AgentError("OTHER", "a selected route failed the final validation")
        routes.append({
            "id": f"R{number}", "rank": number,
            "waypoints": [list(p) for p in route.waypoints],  # exactly what was validated
            "length_m": round(report.length_m, 3),
            "min_clearance_m": round(report.min_clearance_m, 3),
            "validation": {"status": "valid", "checks": {
                "obstacle_clearance": True, "bounds": True, "altitude": True, "distance": True}},
        })

    result = {
        **_base(task.request, scene.id, task.attempts),
        "preference": scene.preference,
        "constraints_applied": {
            "start": list(scene.start), "goal": list(scene.goal),
            "max_altitude": scene.max_altitude, "max_distance": scene.max_distance,
            "clearance": scene.clearance, "obstacle_ids": [box.id for box in scene.obstacles]},
        "routes": routes,
        "recommended_route_id": routes[0]["id"] if routes else None,
        "rejected_routes": [
            {"id": f"X{i}", "waypoints": [list(p) for p in r.waypoints],
             "failed_checks": r.report.failed_checks}
            for i, r in enumerate(list(task.rejected.values())[:MAX_REJECTED_SHOWN], start=1)],
    }

    if len(routes) == 3:
        result["status"] = "ok"
    elif routes:
        result["status"] = "partial"
        result["shortfall"] = {
            "kind": "budget_exhausted", "code": "SEARCH_BUDGET_EXHAUSTED",
            "reason": f"Only {len(routes)} distinct valid route(s) were found after {task.attempts} "
                      "search attempts. It was not proven that no others exist."}
    elif task.proof:
        result["status"] = "infeasible"
        result["shortfall"] = {"kind": "proven", "code": task.proof[0], "reason": task.proof[1]}
    else:
        if task.attempts < MAX_ATTEMPTS:
            raise AgentError("OTHER", "the search ended early without a route or a proof")
        result["status"] = "not_found"
        result["shortfall"] = {
            "kind": "budget_exhausted", "code": "SEARCH_BUDGET_EXHAUSTED",
            "reason": f"No valid route after {task.attempts} attempts, and it could not be "
                      "proven that none exists."}

    result["explanation"] = _explain(task, result, notes)
    return check_schema(result)


def _explain(task: Task, result: dict, notes: tuple[str, ...]) -> str:
    routes = result["routes"]
    if routes:
        kind = ("shortest" if task.scene.preference == "shortest" else "greatest-clearance")
        best = routes[0]
        parts = [f"R1 is recommended: the {kind} of {len(routes)} distinct valid route(s) found, "
                 f"{best['length_m']:.3f} m long with a minimum clearance of "
                 f"{best['min_clearance_m']:.3f} m."]
        parts += [f"{r['id']}: {r['length_m']:.3f} m, clearance {r['min_clearance_m']:.3f} m."
                  for r in routes[1:]]
        if not task.scene.obstacles:
            parts.append("There are no obstacles; the clearance figure is the size of the space.")
    else:
        parts = [result["shortfall"]["reason"]]
    failed = sorted({c for r in result["rejected_routes"] for c in r["failed_checks"]})
    if failed:
        parts.append(f"Rejected candidates failed: {', '.join(failed)}.")
    before, after = task.start_scene, task.scene
    changed = [f"{name} {getattr(before, name)} -> {getattr(after, name)}"
               for name in ("max_altitude", "max_distance", "clearance", "preference")
               if getattr(before, name) != getattr(after, name)]
    if before.obstacles != after.obstacles:
        changed.append(f"obstacles now {', '.join(b.id for b in after.obstacles) or 'none'}")
    if changed:
        parts.append(f"Changes applied: {'; '.join(changed)}.")
    if task.refused:
        parts.append(f"Refused changes: {'; '.join(dict.fromkeys(task.refused))}.")
    return " ".join([*parts, *notes])


def to_session(task: Task, result: dict, history: list) -> Session:
    """What to remember: the current limits and the best routes known so far."""
    chosen = [r.waypoints for r in task.selected()]
    others = [r.waypoints for r in rank(list(task.valid.values()), task.scene.preference)
              if r.waypoints not in chosen]
    entry = {"request": task.request, "status": result["status"], "attempts": task.attempts,
             "routes": result["routes"], "rejected_routes": result["rejected_routes"]}
    return Session(task.scene, [*chosen, *others][:MAX_STORED_ROUTES], [*history, entry][-MAX_HISTORY:])
