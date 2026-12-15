"""Command line entry point.

python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." \
    --out result.json [--session session.json]

Exit code 0 whenever a result file was written, including infeasible and error results.
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from agent.llm import LLMError, load_llm
from agent.log import Log
from agent.loop import handle
from agent.result import check_schema, error_result, to_session
from nav.scene import SceneError, load_scene
from nav.session import load_session, save_session, write_json

ROOT = Path(__file__).parent


def arguments(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plan drone routes from a plain-language request.")
    parser.add_argument("--scene", required=True, type=Path, help="scene JSON file")
    parser.add_argument("--request", required=True, help="what you want, in plain language")
    parser.add_argument("--out", required=True, type=Path, help="where to write the result")
    parser.add_argument("--session", type=Path, help="remember constraints between calls")
    return parser.parse_args(argv)


def open_log() -> Log:
    folder = Path(os.environ.get("LOG_DIR") or ROOT / "logs")
    name = f"run-{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}.jsonl"
    try:
        return Log(folder / name)
    except OSError:
        print("warning: cannot write logs; continuing without a log file", file=sys.stderr)
        return Log()


def process(args: argparse.Namespace, log: Log) -> dict:
    """Load, run the agent, save the session. Returns the result to be written."""
    try:
        # A session, once it exists, holds the current constraints. --scene then only
        # tells us which folder "case B" refers to.
        history, routes = [], []
        if args.session and args.session.exists():
            session = load_session(args.session)
            scene, routes, history = session.scene, session.routes, session.history
        else:
            scene = load_scene(args.scene)
    except SceneError as error:
        return check_schema(error_result(args.request, "MALFORMED_INPUT", str(error)))

    try:
        llm = load_llm()
    except LLMError as error:
        return check_schema(error_result(args.request, "LLM_FAILURE", str(error)))

    result, task = handle(args.request, scene, args.scene.parent, llm, log, routes)

    if args.session and result["status"] != "error":
        try:
            save_session(args.session, to_session(task, result, history))
        except OSError as error:
            return check_schema(error_result(
                args.request, "OTHER", f"could not save the session: {error.strerror}", task))
    return result


def main(argv=None) -> int:
    args = arguments(argv)
    load_dotenv(ROOT / ".env", override=False)  # variables already set in the shell win
    log = open_log()
    try:
        result = process(args, log)
    except Exception as error:  # last resort: still leave an honest result behind
        result = error_result(args.request, "OTHER", f"{type(error).__name__}: {error}"[:300])
    if result["status"] == "error":
        log("error", **result["error"])
    try:
        write_json(args.out, result)
    except OSError as error:
        print(f"cannot write {args.out}: {error.strerror}", file=sys.stderr)
        return 1
    recommended = result["recommended_route_id"] or "none"
    print(f"status={result['status']} recommended={recommended} attempts={result['attempts']} "
          f"-> {args.out}")
    if result["status"] == "error":
        print(result["error"]["message"], file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
