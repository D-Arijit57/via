"""Talk to a language model. No other file knows which provider is in use."""

import json
import math
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import openai

MAX_RETRIES = 3          # from the assignment: a failed call may be retried at most 3 times
MAX_WAIT_S = 60.0
MAX_ERROR_CHARS = 300
OLLAMA_URL = "http://localhost:11434/v1"
OLLAMA_MODEL = "qwen3:8b"
# Local "thinking" models spend about a minute per reply on a laptop; choosing a tool does not need it.
OLLAMA_REASONING = "none"
TIMEOUT_S = {"openai": 60.0, "ollama": 180.0}  # a local model is slow to load the first time


class LLMError(Exception):
    """The model could not be used. The message never contains the API key."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON text written by the model; the caller must check it


@dataclass(frozen=True)
class Reply:
    message: dict                    # to be added to the conversation as it is
    calls: tuple[ToolCall, ...] = ()


def make_reply(text: str = "", tool_calls: list[dict] | None = None) -> Reply:
    message = {"role": "assistant", "content": text}
    calls = []
    for item in tool_calls or []:
        function = item.get("function") or {}
        calls.append(ToolCall(item.get("id") or "", function.get("name") or "",
                              function.get("arguments") or "{}"))
    if tool_calls:
        # Sent back untouched: some providers require their own extra fields here.
        message["tool_calls"] = tool_calls
    return Reply(message, tuple(calls))


class ChatLLM:
    """Any service that speaks the OpenAI chat format, including a local Ollama."""

    def __init__(self, provider: str, model: str, api_key: str, base_url: str | None,
                 timeout: float, sleep: Callable = time.sleep, http_client=None):
        self.provider, self.model = provider, model
        self.on_retry: Callable = lambda number, reason, wait: None  # the agent logs here
        self._key, self._sleep = api_key, sleep
        self._temperature: float | None = 0.0
        self.reasoning: str | None = None  # how much the model may "think"; None = its default
        try:
            # max_retries=0: we count retries ourselves, to obey the limit and log them.
            self._client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=timeout,
                                         max_retries=0, http_client=http_client)
        except Exception as error:
            raise LLMError(self._clean(error)) from None

    def _clean(self, error: Exception) -> str:
        text = f"{type(error).__name__}: {error}"
        if self._key:
            text = text.replace(self._key, "[key]")
        return text[:MAX_ERROR_CHARS]

    def _send(self, messages: list, tools: list) -> Reply:
        options = {} if self._temperature is None else {"temperature": self._temperature}
        if self.reasoning:
            options["reasoning_effort"] = self.reasoning
        response = self._client.chat.completions.create(
            model=self.model, messages=messages, tools=tools, **options)
        if not getattr(response, "choices", None):
            raise ValueError("the server replied without any choices")
        message = response.choices[0].message
        calls = [call.model_dump(exclude_none=True) for call in message.tool_calls or []]
        return make_reply(message.content or "", calls)

    def complete(self, messages: list, tools: list) -> Reply:
        retries = 0
        while True:
            try:
                return self._send(messages, tools)
            except openai.BadRequestError as error:
                if self._temperature is not None and error.param == "temperature":
                    self._temperature = None  # some models accept only their default
                    continue
                if self.reasoning and ("reasoning" in str(error).lower() or "think" in str(error).lower()):
                    self.reasoning = None  # this model or server does not offer the setting
                    continue
                # Some servers answer 400 when the MODEL wrote a broken tool call.
                if error.code != "tool_use_failed":
                    raise LLMError(self._clean(error)) from None
                failure, wait = error, 0.0
            except (openai.APIConnectionError, openai.RateLimitError,
                    openai.InternalServerError, ValueError) as error:
                failure, wait = error, _wait_time(error, retries)
            except Exception as error:  # wrong key, unknown model, anything else
                raise LLMError(self._clean(error)) from None

            if retries == MAX_RETRIES:
                raise LLMError(f"gave up after {MAX_RETRIES} retries. {self._clean(failure)}") from None
            retries += 1
            self.on_retry(retries, self._clean(failure), wait)
            self._sleep(wait)


def _wait_time(error: Exception, retries: int) -> float:
    """Obey the server's Retry-After if it gives one, otherwise wait 1, 2, then 4 seconds."""
    response = getattr(error, "response", None)
    try:
        asked = float(response.headers["retry-after"])
    except (AttributeError, KeyError, TypeError, ValueError):
        asked = math.nan
    return min(max(asked, 0.0), MAX_WAIT_S) if math.isfinite(asked) else 2.0 ** retries


class ScriptedLLM:
    """A pretend model for tests: it plays back prepared replies and needs no network."""

    provider = "stub"
    model = "scripted"

    def __init__(self, replies: list | None = None):
        self._replies = None if replies is None else list(replies)
        self.seen: list = []  # what the agent sent, so tests can inspect it
        self.on_retry: Callable = lambda number, reason, wait: None

    def complete(self, messages: list, tools: list) -> Reply:
        self.seen.append([dict(m) for m in messages])
        if self._replies is None:
            return _default_step(sum(m["role"] == "assistant" for m in messages))
        if not self._replies:
            raise LLMError("the scripted model has no replies left")
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def call(name: str, number: int = 0, **arguments) -> Reply:
    """Build a reply that asks for one tool."""
    return make_reply(tool_calls=[{"id": f"call_{number}_{name}", "type": "function",
                                   "function": {"name": name, "arguments": json.dumps(arguments)}}])


def _default_step(step: int) -> Reply:
    """LLM_PROVIDER=stub: a fixed order of searches. It does NOT read the request."""
    plan = [("generate_routes", {"strategy": "direct"}),
            ("generate_routes", {"strategy": "around"}),
            ("generate_routes", {"strategy": "around", "margin": 1.0}),
            ("generate_routes", {"strategy": "max_clearance"})]
    name, arguments = plan[step] if step < len(plan) else ("finish", {})
    return call(name, step, **arguments)


def load_llm(env: Mapping[str, str] = os.environ, **extra):
    """Choose the model from settings. LLM_PROVIDER is the only switch."""
    provider = env.get("LLM_PROVIDER", "openai").strip().lower()
    if provider == "stub":
        return ScriptedLLM()
    if provider == "ollama":
        model = env.get("OLLAMA_MODEL") or OLLAMA_MODEL
        key, url = "ollama", env.get("OLLAMA_BASE_URL") or OLLAMA_URL  # Ollama needs no real key
    elif provider == "openai":
        model, key = env.get("LLM_MODEL"), env.get("LLM_API_KEY", "").strip()
        url = env.get("LLM_BASE_URL") or None
        missing = [name for name, value in (("LLM_MODEL", model), ("LLM_API_KEY", key)) if not value]
        if missing:
            raise LLMError(f"missing setting: {', '.join(missing)}")
    else:
        raise LLMError("LLM_PROVIDER must be openai, ollama or stub")
    try:
        timeout = float(env.get("LLM_TIMEOUT") or TIMEOUT_S[provider])
    except ValueError:
        raise LLMError("LLM_TIMEOUT must be a number of seconds") from None
    llm = ChatLLM(provider, model, key, url, timeout, **extra)
    if provider == "ollama":
        llm.reasoning = env.get("OLLAMA_REASONING") or OLLAMA_REASONING
    else:
        llm.reasoning = env.get("LLM_REASONING") or None  # sent only if asked for
    return llm
