"""run.py as a user runs it: a separate process, offline."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agent.result import check_schema

ROOT = Path(__file__).parent.parent
ASK = "Find three routes and recommend the shortest."


def run(tmp_path, scene, request=ASK, session=None, **settings):
    out = tmp_path / "out" / "result.json"
    command = [sys.executable, str(ROOT / "run.py"), "--scene", str(scene), "--request", request,
               "--out", str(out)]
    if session:
        command += ["--session", str(session)]
    env = {**os.environ, "LLM_PROVIDER": "stub", "LOG_DIR": str(tmp_path / "logs"), **settings}
    done = subprocess.run(command, env=env, cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    return check_schema(json.loads(out.read_text()))


def log_lines(tmp_path):
    return [json.loads(line) for path in (tmp_path / "logs").glob("*.jsonl")
            for line in path.read_text().splitlines()]


@pytest.mark.parametrize("case, status", [("a", "ok"), ("c", "infeasible")])
def test_public_case(tmp_path, case, status):
    result = run(tmp_path, ROOT / "datasets" / f"case_{case}.json")
    assert result["status"] == status and result["request"] == ASK
    events = {line["event"] for line in log_lines(tmp_path)}
    assert {"request", "tool_call", "validation", "decision"} <= events


@pytest.mark.parametrize("text", ["{not json", '{"id": "A"}', None], ids=["broken", "incomplete", "missing"])
def test_malformed_input_still_writes_a_result(tmp_path, text):
    scene = tmp_path / "scene.json"
    if text is not None:
        scene.write_text(text)
    result = run(tmp_path, scene)
    assert result["status"] == "error" and result["error"]["code"] == "MALFORMED_INPUT"
    assert result["scene_id"] == "unknown" and result["constraints_applied"] is None


def test_session_keeps_constraints_between_calls(tmp_path):
    session = tmp_path / "session.json"
    scene = tmp_path / "case_a.json"
    data = json.loads((ROOT / "datasets" / "case_a.json").read_text())
    scene.write_text(json.dumps({**data, "clearance": 0.7}))
    run(tmp_path, scene, session=session)
    scene.write_text("now broken")  # the session, not the file, holds the constraints
    second = run(tmp_path, scene, session=session)
    assert second["status"] == "ok" and second["constraints_applied"]["clearance"] == 0.7
    assert len(json.loads(session.read_text())["history"]) == 2


def test_broken_session_is_an_input_error(tmp_path):
    session = tmp_path / "session.json"
    session.write_text("[]")
    result = run(tmp_path, ROOT / "datasets" / "case_a.json", session=session)
    assert result["error"]["code"] == "MALFORMED_INPUT"
    assert session.read_text() == "[]"  # left as it was


def test_unreachable_model_is_retried_then_reported_without_leaking_the_key(tmp_path):
    secret = "secret-key-98765"
    result = run(tmp_path, ROOT / "datasets" / "case_a.json", LLM_PROVIDER="openai",
                 LLM_API_KEY=secret, LLM_MODEL="m", LLM_BASE_URL="http://127.0.0.1:9/v1")
    assert result["error"]["code"] == "LLM_FAILURE"
    assert [line["retry"] for line in log_lines(tmp_path) if line["event"] == "llm_retry"] == [1, 2, 3]
    written = "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file())
    assert secret not in written


def test_missing_key_is_reported(tmp_path):
    result = run(tmp_path, ROOT / "datasets" / "case_a.json", LLM_PROVIDER="openai",
                 LLM_API_KEY="", LLM_MODEL="m")
    assert result["error"]["code"] == "LLM_FAILURE" and "LLM_API_KEY" in result["error"]["message"]
