"""The three things the model may ask for, and the state of one request."""

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from agent.guard import mentions_case, unasked_loosening
from agent.log import Log
from nav.planner import STRATEGIES, Route, evaluate, generate, prove_infeasible, select
from nav.scene import Scene, SceneError
from nav.session import CHANGE_KEYS, apply_changes, describe_changes

MAX_ATTEMPTS = 12        # from the assignment
MAX_RETRIES = 3          # from the assignment
MAX_ARGUMENT_CHARS = 10_000
MAX_REJECTED_KEPT = 10
SIMPLE_ID = r"[A-Za-z0-9_-]{1,20}"


class ToolError(Exception):
    """The model asked for something wrong. The message is sent back so it can fix it."""


class AgentError(Exception):
    """The request cannot be completed. `code` is one of the result schema's error codes."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _tool(name: str, description: str, properties: dict, required: tuple = ()) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": list(required)}}}


_POINT = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}

TOOLS = [
    _tool("update_constraints",
          "Change limits, preference or obstacles. Send only what the request asks to change.",
          {"preference": {"type": "string", "enum": ["shortest", "clearance"]},
           "max_altitude": {"type": "number"}, "max_distance": {"type": "number"},
           "clearance": {"type": "number"},
           "use_case": {"type": "string", "description": "Use the obstacles of another case, e.g. 'B'."},
           "add_obstacles": {"type": "array", "items": {
               "type": "object", "properties": {"id": {"type": "string"}, "min": _POINT, "max": _POINT},
               "required": ["min", "max"]}},
           "remove_obstacle_ids": {"type": "array", "items": {"type": "string"}}}),
    _tool("generate_routes",
          "Search for routes and validate them. 'direct' tries a straight line, 'around' goes "
          "around obstacles, 'max_clearance' looks for the widest safe routes. 'margin' (metres) "
          "keeps extra room and gives wider, different routes.",
          {"strategy": {"type": "string", "enum": list(STRATEGIES)}, "margin": {"type": "number"}},
          ("strategy",)),
    _tool("finish", "End the request. Refused if the search is not complete yet.",
          {"summary": {"type": "string", "description": "Optional one-line note."}}),
]


def retrying(log: Log, name: str, action):
    """Run a tool; if it crashes, try again up to 3 times."""
    for number in range(MAX_RETRIES + 1):
        try:
            return action()
        except SceneError:
            raise  # bad input: trying again cannot help
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"[:300]
            if number < MAX_RETRIES:
                log("tool_retry", tool=name, retry=number + 1, reason=failure)
    log("tool_failed", tool=name, reason=failure)
    raise AgentError("TOOL_FAILURE", f"{name} still failed after {MAX_RETRIES} retries. {failure}")


@dataclass
class Task:
    """Everything known about one request. Only this code changes it, never the model."""

    request: str
    scene: Scene
    case_folder: Path
    log: Log
    stored: list = field(default_factory=list)  # routes from earlier requests

    def __post_init__(self):
        self.start_scene = self.scene
        self.attempts = 0
        self.valid: dict[tuple, Route] = {}
        self.rejected: dict[tuple, Route] = {}
        self.tried: set[tuple[str, float]] = set()
        self.proof: tuple[str, str] | None = None
        self.refused: list[str] = []
        self.unapplied: str | None = None  # a change that failed and was never made good
        self._selected: list[Route] | None = None
        self._keep_valid(self.stored)

    def _keep_valid(self, routes) -> None:
        """Re-check routes against the CURRENT limits. Anything no longer valid is dropped."""
        self.valid = {}
        for waypoints in dict.fromkeys(tuple(map(tuple, r)) for r in routes):
            try:
                valid, _ = evaluate(self.scene, [waypoints])
            except ValueError:
                continue  # belongs to another start or goal
            self.valid.update((r.waypoints, r) for r in valid)
        self._selected = None

    def selected(self) -> list[Route]:
        if self._selected is None:
            self._selected = select(list(self.valid.values()), self.scene.preference)
        return self._selected

    # ------------------------------------------------------------ what the model is shown

    def aliases(self) -> dict[str, str]:
        """Name shown to the model -> real id. Free text from a file is not passed on,
        unless the user typed that name in the request."""
        shown: dict[str, str] = {}
        for number, box in enumerate(self.scene.obstacles, start=1):
            simple = re.fullmatch(SIMPLE_ID, box.id) or box.id.lower() in self.request.lower()
            name = box.id if simple else f"obstacle_{number}"
            while name in shown:
                name += "_"
            shown[name] = box.id
        return shown

    def situation(self) -> dict:
        s = self.scene
        names = list(self.aliases())
        return {
            "start": s.start, "goal": s.goal, "max_altitude": s.max_altitude,
            "max_distance": s.max_distance, "clearance": s.clearance, "preference": s.preference,
            "bounds": [s.bounds.lo, s.bounds.hi], "obstacle_count": len(s.obstacles),
            "obstacles": [{"id": n, "min": b.lo, "max": b.hi}
                          for n, b in list(zip(names, s.obstacles))[:20]],
            "routes_already_known": len(self.valid),
        }

    # ------------------------------------------------------------ rules for ending

    def missing(self) -> str | None:
        """Why the request may not end yet, or None if it may."""
        if self.unapplied:
            return (f"a constraint change failed: {self.unapplied}. Send it again correctly, or call "
                    "update_constraints with no fields if the request asks for no change")
        if self.attempts >= MAX_ATTEMPTS:
            return None
        if self.attempts == 0:
            return "no search has been run yet"
        if self.proof:
            return None
        done = {strategy if strategy != "around" or not margin else "wider"
                for strategy, margin in self.tried}
        needed = ["max_clearance"] if self.scene.preference == "clearance" else ["around"]
        if len(self.selected()) < 3:
            needed = ["around", "wider", "max_clearance"]
        left = ["around with a margin above 0" if n == "wider" else n for n in needed if n not in done]
        if left:
            return f"try: {', '.join(left)}"
        if not self.selected():
            return "no valid route yet and none is proven impossible; try other margins"
        return None

    # ------------------------------------------------------------ the tools

    def update(self, arguments: dict) -> dict:
        unknown = set(arguments) - set(CHANGE_KEYS)
        if unknown:
            raise ToolError(f"unknown field; allowed: {', '.join(CHANGE_KEYS)}")
        changes = {k: v for k, v in arguments.items() if v is not None and v != [] and v != ""}
        aliases = self.aliases()
        if isinstance(changes.get("remove_obstacle_ids"), list):
            changes["remove_obstacle_ids"] = [aliases.get(n, n) if isinstance(n, str) else n
                                              for n in changes["remove_obstacle_ids"]]
        if isinstance(changes.get("add_obstacles"), list):
            changes["add_obstacles"] = [
                {"id": f"added_{len(self.scene.obstacles) + i}", **o} if isinstance(o, dict) else o
                for i, o in enumerate(changes["add_obstacles"], start=1)]
        try:
            new = retrying(self.log, "update_constraints",
                           lambda: apply_changes(self.scene, changes, self.case_folder))
        except SceneError as error:
            case = changes.get("use_case")
            if isinstance(case, str):
                if mentions_case(self.request, case):
                    # The user asked for this case and its file cannot be used.
                    raise AgentError("MALFORMED_INPUT", f"case {case[:32]}: {error}") from None
                raise ToolError("the request does not mention that case") from None
            self.unapplied = str(error)
            raise ToolError(f"change not applied: {error}") from None

        problems = unasked_loosening(self.scene, new, changes, self.request)
        if problems:
            self.refused += problems
            self.log("change_refused", reasons=problems)
            raise ToolError("change refused: " + "; ".join(problems) +
                            ". Keep the current values unless the user asked for a new one.")

        notes = describe_changes(self.scene, new)
        self.unapplied = None
        if new != self.scene:
            known = list(self.valid)
            self.scene = new
            self.tried, self.rejected, self.proof = set(), {}, None
            self._keep_valid([*known, *self.stored])
        self.log("constraints_changed", changes=notes)
        return {"applied": notes, "now": self.situation()}

    def search(self, arguments: dict) -> dict:
        if set(arguments) - {"strategy", "margin"}:
            raise ToolError("generate_routes takes only 'strategy' and 'margin'")
        strategy, margin = arguments.get("strategy"), arguments.get("margin")
        margin = 0.0 if margin is None else margin
        if strategy not in STRATEGIES:
            raise ToolError(f"strategy must be one of {', '.join(STRATEGIES)}")
        largest = math.dist(self.scene.bounds.lo, self.scene.bounds.hi)
        if (isinstance(margin, bool) or not isinstance(margin, (int, float))
                or not 0 <= margin <= largest):
            raise ToolError(f"margin must be a number from 0 to {largest:.1f}")
        key = (strategy, 0.0 if strategy == "direct" else round(float(margin), 3))
        if key in self.tried:
            return {"note": "this exact search was already run", **self.summary()}
        if self.attempts >= MAX_ATTEMPTS:
            return {"note": "the attempt limit is reached; call finish", **self.summary()}

        self.attempts += 1
        if self.tried and not self.valid:
            self.log("retry", attempt=self.attempts, strategy=key[0], margin=key[1],
                     reason="no valid route yet; trying another strategy")
        scene = self.scene

        def action():
            valid, rejected = evaluate(scene, generate(scene, *key))
            proof = None if valid or self.valid else prove_infeasible(scene)
            return valid, rejected, proof

        valid, rejected, proof = retrying(self.log, "generate_routes", action)
        self.tried.add(key)
        self.valid.update((r.waypoints, r) for r in valid)
        for route in rejected:
            if len(self.rejected) < MAX_REJECTED_KEPT:
                self.rejected[route.waypoints] = route
        self.proof = proof
        self._selected = None
        self.log("validation", attempt=self.attempts, strategy=key[0], margin=key[1],
                 valid=len(valid), rejected_checks=Counter(c for r in rejected for c in r.report.failed_checks),
                 proven_impossible=proof[1] if proof else None)
        return {"found_now": len(valid),
                "rejected_because": sorted({c for r in rejected for c in r.report.failed_checks}),
                **self.summary()}

    def summary(self) -> dict:
        reason = self.missing()
        return {"attempts_used": self.attempts, "attempts_left": MAX_ATTEMPTS - self.attempts,
                "distinct_valid_routes": [
                    {"length_m": round(r.report.length_m, 3),
                     "min_clearance_m": round(r.report.min_clearance_m, 3)} for r in self.selected()],
                "no_route_possible": self.proof[1] if self.proof else None,
                "you_may_finish": reason is None, "still_needed": reason}

    def execute(self, name: str, raw_arguments: str) -> dict:
        """Check and run one tool call. finish is handled by the loop."""
        def reject(value):
            raise ValueError(value)

        try:
            if len(raw_arguments) > MAX_ARGUMENT_CHARS:
                raise ValueError("too long")
            arguments = json.loads(raw_arguments or "{}", parse_constant=reject)
        except (ValueError, RecursionError):
            raise ToolError("arguments are not valid JSON") from None
        if not isinstance(arguments, dict):
            raise ToolError("arguments must be a JSON object")
        if name == "update_constraints":
            return self.update(arguments)
        if name == "generate_routes":
            return self.search(arguments)
        raise ToolError("unknown tool; use update_constraints, generate_routes or finish")
