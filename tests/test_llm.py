"""The real client library runs, but a fake web server answers. No network needed."""

import json

import httpx
import pytest

from agent.llm import LLMError, ScriptedLLM, load_llm

KEY = "test-key-123"
SETTINGS = {"LLM_PROVIDER": "openai", "LLM_MODEL": "m", "LLM_API_KEY": KEY,
            "LLM_BASE_URL": "http://fake.test/v1"}
TOOLS = [{"type": "function", "function": {"name": "finish", "parameters": {"type": "object"}}}]
ASK = [{"role": "user", "content": "hi"}]


def answer(message=None):
    message = message or {"role": "assistant", "content": "ok"}
    return httpx.Response(200, json={"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                                     "choices": [{"index": 0, "finish_reason": "stop", "message": message}]})


def failure(status, headers=None, **error):
    return httpx.Response(status, headers=headers, json={"error": {"message": "no", **error}})


def make(*responses, settings=SETTINGS):
    """A model whose server gives these responses in order. Returns (llm, requests, waits)."""
    queue, requests, waits = list(responses), [], []

    def serve(request):
        requests.append(request)
        response = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(response, Exception):
            raise response
        return response

    client = httpx.Client(transport=httpx.MockTransport(serve))
    return load_llm(settings, sleep=waits.append, http_client=client), requests, waits


def test_tool_call_is_read_and_extra_fields_are_kept():
    tool_call = {"id": "c1", "type": "function", "function": {"name": "finish", "arguments": "{}"},
                 "extra_content": {"signature": "abc"}}
    llm, requests, _ = make(answer({"role": "assistant", "content": None, "tool_calls": [tool_call]}))
    reply = llm.complete(ASK, TOOLS)
    assert (reply.calls[0].name, reply.calls[0].arguments) == ("finish", "{}")
    assert reply.message["tool_calls"][0]["extra_content"] == {"signature": "abc"}
    assert json.loads(requests[0].content)["temperature"] == 0


@pytest.mark.parametrize("first", [
    failure(429), failure(500), failure(503), httpx.ConnectError("down"), httpx.ReadTimeout("slow"),
    failure(400, code="tool_use_failed"), httpx.Response(200, json={"choices": []}),
], ids=["rate limit", "500", "503", "no connection", "timeout", "broken tool call", "empty reply"])
def test_temporary_failures_are_retried(first):
    llm, requests, _ = make(first, answer())
    llm.complete(ASK, TOOLS)
    assert len(requests) == 2


def test_retries_stop_at_three():
    llm, requests, waits = make(failure(500))
    seen = []
    llm.on_retry = lambda number, reason, wait: seen.append(number)
    with pytest.raises(LLMError, match="3 retries"):
        llm.complete(ASK, TOOLS)
    assert len(requests) == 4 and waits == [1, 2, 4] and seen == [1, 2, 3]


@pytest.mark.parametrize("header, waited", [("7", 7), ("99999", 60), ("nan", 1), ("soon", 1), ("-5", 0)])
def test_server_waiting_time_is_obeyed_within_limits(header, waited):
    llm, _, waits = make(failure(429, {"retry-after": header}), answer())
    llm.complete(ASK, TOOLS)
    assert waits == [waited]


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_permanent_failures_are_not_retried(status):
    llm, requests, _ = make(failure(status))
    with pytest.raises(LLMError):
        llm.complete(ASK, TOOLS)
    assert len(requests) == 1


def test_temperature_is_dropped_if_the_model_refuses_it():
    llm, requests, _ = make(failure(400, param="temperature"), answer())
    llm.complete(ASK, TOOLS)
    assert "temperature" not in json.loads(requests[1].content)


def test_key_never_appears_in_an_error():
    llm, _, _ = make(httpx.Response(401, json={"error": {"message": f"bad key {KEY}"}}))
    with pytest.raises(LLMError) as caught:
        llm.complete(ASK, TOOLS)
    assert KEY not in str(caught.value) and "[key]" in str(caught.value)


def test_ollama_needs_only_the_switch():
    llm, requests, _ = make(answer(), settings={"LLM_PROVIDER": "ollama", "LLM_API_KEY": KEY})
    llm.complete(ASK, TOOLS)
    assert str(requests[0].url) == "http://localhost:11434/v1/chat/completions"
    assert KEY not in requests[0].headers["authorization"]  # the hosted key is not sent elsewhere


@pytest.mark.parametrize("settings", [
    {}, {"LLM_PROVIDER": "openai", "LLM_MODEL": "m"}, {"LLM_PROVIDER": "other"},
    {**SETTINGS, "LLM_TIMEOUT": "long"},
])
def test_bad_settings_are_reported(settings):
    with pytest.raises(LLMError):
        load_llm(settings)


def test_stub_needs_no_settings():
    llm = load_llm({"LLM_PROVIDER": "stub"})
    assert isinstance(llm, ScriptedLLM) and llm.complete(ASK, TOOLS).calls[0].name == "generate_routes"


def test_thinking_is_off_for_ollama_only():
    llm, requests, _ = make(answer(), settings={"LLM_PROVIDER": "ollama"})
    llm.complete(ASK, TOOLS)
    assert json.loads(requests[0].content)["reasoning_effort"] == "none"
    llm, requests, _ = make(answer())
    llm.complete(ASK, TOOLS)
    assert "reasoning_effort" not in json.loads(requests[0].content)


def test_thinking_setting_is_dropped_if_the_server_refuses_it():
    refusal = httpx.Response(400, json={"error": {"message": "model does not support thinking"}})
    llm, requests, _ = make(refusal, answer(), settings={"LLM_PROVIDER": "ollama"})
    llm.complete(ASK, TOOLS)
    assert "reasoning_effort" not in json.loads(requests[1].content)


def test_reasoning_can_be_set_for_an_openai_compatible_server():
    llm, requests, _ = make(answer(), settings={**SETTINGS, "LLM_REASONING": "low"})
    llm.complete(ASK, TOOLS)
    assert json.loads(requests[0].content)["reasoning_effort"] == "low"
