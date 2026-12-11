"""Shared provider interface, HTTP adapters, and the scripted provider."""

import ipaddress
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Protocol

from lst_kit.credentials import CredentialFilter
from lst_kit.responses import (
    completion_from_responses,
    consume_responses_sse,
    registered_models,
    responses_payload,
)
from lst_kit.retry import MAX_RETRIES, retry_delay, retry_status
from lst_kit.types import Completion, HarnessError, Message, ProviderHTTPError, Usage


class Provider(Protocol):
    """Every adapter, including a local model with no tool API, implements this."""

    name: str

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        cache_prefix: bool = True,
        stream: bool = False,
        on_delta: Callable[[str], None] | None = None,
        tools: list | None = None,
    ) -> Completion: ...


# Anthropic rejects cache_control on a short prefix. 4000 chars is about 1000 tokens.
_CACHE_MIN_CHARS = 4000
ANTHROPIC_API_BASE = "https://api.anthropic.com/v1"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
_KEY_HEADERS = {"authorization", "x-api-key", "x-goog-api-key"}


def api_headers(kind: str, key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if kind == "anthropic":
        headers["anthropic-version"] = "2023-06-01"
        if key:
            headers["x-api-key"] = key
    elif kind == "gemini" and key:
        headers["x-goog-api-key"] = key
    elif kind == "openai" and key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def post_json(
    url: str, payload: dict, headers: dict, timeout: float, *, provider: str = "", api_key_env: str = ""
) -> dict:
    with _open(url, payload, headers, timeout, provider=provider, api_key_env=api_key_env) as response:
        raw = response.read().decode()
    return _request_credentials(headers, api_key_env).data(_decode_json(url, raw))


def get_json(url: str, headers: dict, timeout: float, *, provider: str, api_key_env: str) -> dict:
    """Fetch provider metadata once, so a failed diagnostic does not retry."""
    with _open(url, None, headers, timeout, provider=provider, api_key_env=api_key_env, max_retries=0) as response:
        return _request_credentials(headers, api_key_env).data(_decode_json(url, response.read().decode()))


def probe_base(base_url: str, timeout: float = 2.0) -> str:
    """One GET, no retry. Used by `lst-kit init` so a down server fails fast."""
    url = base_url.rstrip("/") + "/models"
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read(32)
    except urllib.error.HTTPError as exc:
        return f"{_public_url(url)} returned {exc.code}"
    except urllib.error.URLError as exc:
        return str(explain_url_error(base_url, exc))
    except OSError as exc:
        return str(explain_url_error(base_url, urllib.error.URLError(exc)))
    return f"reachable ({_public_url(url)})"


def explain_url_error(url: str, exc: urllib.error.URLError) -> HarnessError:
    host = _public_url(url)
    reason = exc.reason
    text = str(reason).lower()
    timed_out = isinstance(reason, TimeoutError) or "timed out" in text
    if timed_out:
        return HarnessError(f"timed out contacting {host}. The server did not answer in time.", retry=True)
    refused = "refused" in text or "nodename" in text or "name or service not known" in text
    if refused:
        hint = ""
        if ":11434" in host:
            hint = " Start Ollama with `ollama serve`, then `ollama pull llama3.2`."
        return HarnessError(f"nothing is listening at {host}.{hint} Or run `lst-kit run --mock`.", retry=True)
    return HarnessError(CredentialFilter().text(f"could not reach {host}: {reason}"), retry=True)


def _open(
    url: str,
    payload: dict | None,
    headers: dict,
    timeout: float,
    *,
    provider: str = "",
    api_key_env: str = "",
    max_retries: int = MAX_RETRIES,
    sleep=time.sleep,
    rng=None,
):
    """Open a JSON request with retries before the response body starts."""
    credentials = _request_credentials(headers, api_key_env)
    _check_url(url, headers, credentials)
    body = json.dumps(credentials.data(payload)).encode() if payload is not None else None
    last = HarnessError(f"could not reach {_public_url(url)}", retry=False)
    retries = 0
    while True:
        request = urllib.request.Request(url, data=body)
        for name, value in headers.items():
            if name.lower() in _KEY_HEADERS:
                request.add_unredirected_header(name, value)
            else:
                request.add_header(name, value)
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            with exc:
                if exc.code in {401, 403}:
                    credential = api_key_env or "Authentication"
                    message = f"{credential} was rejected by {provider or _public_url(url)}"
                else:
                    raw = exc.read(16_385)
                    detail = credentials.text(raw.decode(errors="replace"))[:800] if len(raw) <= 16_384 else ""
                    message = f"{_public_url(url)} returned {exc.code}"
                    if detail:
                        message = f"{message}: {detail}"
            last = ProviderHTTPError(credentials.text(message), status=exc.code, retry=retry_status(exc.code))
        except urllib.error.URLError as exc:
            problem = explain_url_error(url, exc)
            last = HarnessError(credentials.text(str(problem)), retry=problem.retry)
        if not last.retry or retries >= max_retries:
            raise last
        retries += 1
        sleep(retry_delay(retries, rng))


def _request_credentials(headers: dict[str, str], key_env: str) -> CredentialFilter:
    values = [value.removeprefix("Bearer ") for name, value in headers.items() if name.lower() in _KEY_HEADERS]
    return CredentialFilter(names=(key_env,), values=values)


def _check_url(url: str, headers: dict[str, str], credentials: CredentialFilter) -> None:
    endpoint = urllib.parse.urlsplit(url)
    query = urllib.parse.parse_qsl(endpoint.query, keep_blank_values=True)
    query_contains_credentials = any(credentials.data({name: value}) != {name: value} for name, value in query)
    if endpoint.username is not None or query_contains_credentials:
        raise HarnessError("Provider URLs must keep credentials in the configured API key header")
    if not any(name.lower() in _KEY_HEADERS for name in headers) or endpoint.scheme == "https":
        return
    host = endpoint.hostname or ""
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host.rstrip(".") == "localhost"
    if endpoint.scheme != "http" or not loopback:
        raise HarnessError("Authenticated provider requests require HTTPS outside loopback")


def openai_payload(
    messages: list[Message],
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    tools: list | None = None,
) -> dict:
    payload = {
        "model": model,
        "messages": _chat_messages(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["parameters"],
                },
            }
            for tool in tools
        ]
    return payload


def anthropic_payload(
    messages: list[Message],
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    cache_prefix: bool,
    tools: list | None = None,
) -> dict:
    system_text, turns = _anthropic_turns(messages)
    payload: dict = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": turns,
    }
    cache = cache_prefix and len(system_text) >= _CACHE_MIN_CHARS
    if system_text:
        if cache:
            payload["system"] = [
                {"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}
            ]
        else:
            payload["system"] = system_text
    if tools:
        shaped = [
            {"name": tool["name"], "description": tool["description"], "input_schema": tool["parameters"]}
            for tool in tools
        ]
        if cache:
            shaped[-1] = {**shaped[-1], "cache_control": {"type": "ephemeral"}}
        payload["tools"] = shaped
    return payload


def gemini_payload(
    messages: list[Message], *, temperature: float, max_tokens: int, tools: list | None = None
) -> dict:
    system_text, turns = _gemini_turns(messages)
    payload: dict = {
        "contents": turns,
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
    }
    if system_text:
        payload["systemInstruction"] = {"parts": [{"text": system_text}]}
    if tools:
        payload["tools"] = [
            {
                "functionDeclarations": [
                    {
                        "name": tool["name"],
                        "description": tool["description"],
                        "parameters": tool["parameters"],
                    }
                    for tool in tools
                ]
            }
        ]
    return payload


def completion_from_openai(data: dict, *, model: str, provider: str) -> Completion:
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise HarnessError(f"unexpected response from {provider}") from exc
    usage = data.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    cached = int(details.get("cached_tokens") or usage.get("cache_read_input_tokens") or 0)
    written = int(usage.get("cache_creation_input_tokens") or details.get("cache_creation") or 0)
    return Completion(
        text=_text_content(message.get("content")),
        model=model,
        provider=provider,
        tool_calls=_openai_tool_calls(message),
        usage=Usage(
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            cached_tokens=cached,
            cache_write_tokens=written,
        ),
    )


def completion_from_anthropic(data: dict, *, model: str, provider: str) -> Completion:
    blocks = data.get("content") or []
    text = "".join(block.get("text", "") for block in blocks if isinstance(block, dict) and block.get("type") == "text")
    calls = []
    for block in blocks:
        if isinstance(block, dict) and block.get("type") == "tool_use":
            raw_args = block.get("input") or {}
            calls.append((str(block.get("id") or ""), str(block.get("name") or ""), raw_args if isinstance(raw_args, dict) else {}))
    usage = data.get("usage") or {}
    uncached = int(usage.get("input_tokens") or 0)
    read = int(usage.get("cache_read_input_tokens") or 0)
    written = int(usage.get("cache_creation_input_tokens") or 0)
    return Completion(
        text=text,
        model=model,
        provider=provider,
        tool_calls=tuple(calls),
        usage=Usage(
            input_tokens=uncached + read + written,
            output_tokens=int(usage.get("output_tokens") or 0),
            cached_tokens=read,
            cache_write_tokens=written,
        ),
    )


def completion_from_gemini(data: dict, *, model: str, provider: str) -> Completion:
    try:
        parts = data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError) as exc:
        raise HarnessError(f"unexpected response from {provider}") from exc
    text_parts = []
    calls = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("text"):
            text_parts.append(part["text"])
        call = part.get("functionCall")
        if isinstance(call, dict):
            raw_args = call.get("args") or {}
            name = str(call.get("name") or "")
            calls.append((name, name, raw_args if isinstance(raw_args, dict) else {}))
    text = "".join(text_parts)
    meta = data.get("usageMetadata") or {}
    return Completion(
        text=text,
        model=model,
        provider=provider,
        tool_calls=tuple(calls),
        usage=Usage(
            input_tokens=int(meta.get("promptTokenCount") or 0),
            output_tokens=int(meta.get("candidatesTokenCount") or 0),
            cached_tokens=int(meta.get("cachedContentTokenCount") or 0),
        ),
    )


class OpenAICompatProvider:
    """Chat Completions for compatible servers, with a Responses fallback for OpenAI."""

    def __init__(
        self,
        name: str,
        base_url: str,
        *,
        api_key: str | None = None,
        api_key_env: str = "",
        timeout: float = 120,
        max_retries: int = MAX_RETRIES,
        sleep=time.sleep,
        rng=None,
    ):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.max_retries = max_retries
        self.sleep = sleep
        self.rng = rng

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        cache_prefix: bool = True,
        stream: bool = False,
        on_delta: Callable[[str], None] | None = None,
        tools: list | None = None,
    ) -> Completion:
        del cache_prefix  # These servers cache a stable prefix on their own.
        self._require_key()
        headers = api_headers("openai", self.api_key)
        credentials = _request_credentials(headers, self.api_key_env)
        is_openai = self.name == "openai" or urllib.parse.urlsplit(self.base_url).hostname == "api.openai.com"
        use_responses = is_openai and model not in registered_models()
        if use_responses:
            url = self.base_url + "/responses"
            payload = responses_payload(messages, model=model, max_tokens=max_tokens, tools=tools)
        else:
            url = self.base_url + "/chat/completions"
            payload = openai_payload(
                messages, model=model, temperature=temperature, max_tokens=max_tokens, tools=tools
            )
        if stream:
            payload["stream"] = True
            if not use_responses:
                payload["stream_options"] = {"include_usage": True}
        try:
            response = self._open_chat(url, payload, headers)
        except ProviderHTTPError as exc:
            if not stream or exc.status != 400:
                raise
            payload.pop("stream", None)
            payload.pop("stream_options", None)
            response = self._open_chat(url, payload, headers)
            stream = False
        deltas = []
        try:
            with response:
                completion = _read_openai_body(
                    response, url=url, model=model, provider=self.name,
                    stream=stream, on_delta=deltas.append if on_delta else None, use_responses=use_responses,
                )
        except HarnessError as exc:
            raise HarnessError(credentials.text(str(exc)), retry=exc.retry) from None
        if completion.usage.estimated:
            prompt = "\n".join(message.content for message in messages)
            completion.usage.input_tokens = max(1, len(prompt) // 4)
        if on_delta and deltas:
            credentials.emit(deltas, on_delta)
        return credentials.completion(completion)

    def _open_chat(self, url: str, payload: dict, headers: dict):
        try:
            return _open(
                url,
                payload,
                headers,
                self.timeout,
                provider=self.name,
                api_key_env=self.api_key_env,
                max_retries=self.max_retries,
                sleep=self.sleep,
                rng=self.rng,
            )
        except HarnessError as exc:
            hinted = self._hint(exc)
            if hinted is exc:
                raise
            raise hinted from exc

    def _hint(self, exc: HarnessError) -> HarnessError:
        if self.name != "ollama" or "ollama serve" in str(exc):
            return exc
        if "nothing is listening" not in str(exc) and "timed out contacting" not in str(exc):
            return exc
        return HarnessError(
            f"{exc} Start Ollama with `ollama serve`, then `ollama pull llama3.2`.",
            retry=exc.retry,
        )

    def _require_key(self) -> None:
        if self.api_key_env and not self.api_key:
            raise HarnessError(f"{self.name} needs {self.api_key_env} in the environment")


class AnthropicProvider:
    def __init__(self, name: str, *, api_key: str | None, api_key_env: str, timeout: float = 120):
        self.name = name
        self.api_key = api_key
        self.api_key_env = api_key_env
        self.timeout = timeout

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        cache_prefix: bool = True,
        stream: bool = False,
        on_delta: Callable[[str], None] | None = None,
        tools: list | None = None,
    ) -> Completion:
        del stream, on_delta  # Anthropic stays one JSON response. OpenAI-compatible servers stream.
        if not self.api_key:
            raise HarnessError(f"{self.name} needs {self.api_key_env} in the environment")
        payload = anthropic_payload(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            cache_prefix=cache_prefix,
            tools=tools,
        )
        data = post_json(
            ANTHROPIC_API_BASE + "/messages", payload, api_headers("anthropic", self.api_key), self.timeout,
            provider=self.name, api_key_env=self.api_key_env,
        )
        return completion_from_anthropic(data, model=model, provider=self.name)


class GeminiProvider:
    def __init__(self, name: str, *, api_key: str | None, api_key_env: str, timeout: float = 120):
        self.name = name
        self.api_key = api_key
        self.api_key_env = api_key_env
        self.timeout = timeout

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        cache_prefix: bool = True,
        stream: bool = False,
        on_delta: Callable[[str], None] | None = None,
        tools: list | None = None,
    ) -> Completion:
        del cache_prefix, stream, on_delta  # Record cachedContentTokenCount when the API sends it.
        if not self.api_key:
            raise HarnessError(f"{self.name} needs {self.api_key_env} in the environment")
        payload = gemini_payload(messages, temperature=temperature, max_tokens=max_tokens, tools=tools)
        safe_model = urllib.parse.quote(model.removeprefix("models/"), safe="")
        url = f"{GEMINI_API_BASE}/models/{safe_model}:generateContent"
        data = post_json(
            url, payload, api_headers("gemini", self.api_key), self.timeout,
            provider=self.name, api_key_env=self.api_key_env,
        )
        return completion_from_gemini(data, model=model, provider=self.name)


class MockProvider:
    """Replay scripted replies. Token counts are chars/4, since there is no API usage block."""

    def __init__(self, replies: list[str]):
        self.name = "mock"
        self.replies = list(replies)
        self.calls: list[dict] = []

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        cache_prefix: bool = True,
        stream: bool = False,
        on_delta: Callable[[str], None] | None = None,
        tools: list | None = None,
    ) -> Completion:
        del temperature, max_tokens, stream, on_delta, tools
        self.calls.append({"model": model, "messages": list(messages), "cache_prefix": cache_prefix})
        text = self.replies.pop(0) if self.replies else "FINAL\ndone"
        prompt = "\n".join(message.content for message in messages)
        return Completion(
            text=text,
            model=model,
            provider=self.name,
            usage=Usage(
                input_tokens=max(1, len(prompt) // 4),
                output_tokens=max(1, len(text) // 4),
                cached_tokens=0,
                estimated=True,
            ),
        )


def _decode_json(url: str, raw: str) -> dict:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HarnessError(f"{_public_url(url)} returned non-json") from exc
    if not isinstance(data, dict):
        raise HarnessError(f"{_public_url(url)} returned a non-object")
    return data


def _read_openai_body(
    response, *, url: str, model: str, provider: str, stream: bool, on_delta, use_responses: bool
) -> Completion:
    parse_json = completion_from_responses if use_responses else completion_from_openai
    consume_sse = consume_responses_sse if use_responses else _consume_sse
    ctype = (response.headers.get("Content-Type") or "").lower()
    if stream and "text/event-stream" in ctype:
        lines = (raw.decode(errors="replace") for raw in response)
        return consume_sse(lines, model=model, provider=provider, on_delta=on_delta)
    raw = response.read().decode()
    if stream and raw.lstrip().startswith("data:"):
        return consume_sse(raw.splitlines(), model=model, provider=provider, on_delta=on_delta)
    return parse_json(_decode_json(url, raw), model=model, provider=provider)


def _consume_sse(lines, *, model: str, provider: str, on_delta) -> Completion:
    parts: list[str] = []
    usage = Usage()
    saw_usage = False
    try:
        for raw_line in lines:
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = chunk.get("choices") or []
            if choices:
                delta = (choices[0].get("delta") or {}).get("content") or ""
                if delta:
                    parts.append(delta)
                    if on_delta is not None:
                        on_delta(delta)
            raw_usage = chunk.get("usage")
            if isinstance(raw_usage, dict) and raw_usage:
                saw_usage = True
                details = raw_usage.get("prompt_tokens_details") or {}
                cached = details.get("cached_tokens") or raw_usage.get("cache_read_input_tokens") or 0
                usage = Usage(
                    input_tokens=int(raw_usage.get("prompt_tokens") or 0),
                    output_tokens=int(raw_usage.get("completion_tokens") or 0),
                    cached_tokens=int(cached or 0),
                    cache_write_tokens=int(raw_usage.get("cache_creation_input_tokens") or 0),
                )
    except Exception as exc:
        if parts:
            raise HarnessError("stream ended after partial output; not retried", retry=False) from exc
        raise HarnessError(f"stream failed before any output: {type(exc).__name__}", retry=True) from exc
    text = "".join(parts)
    if not saw_usage:
        usage = Usage(output_tokens=max(1, len(text) // 4) if text else 0, estimated=True)
    return Completion(text=text, usage=usage, model=model, provider=provider)


def _public_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", ""))


def _text_content(content) -> str:
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content or ""


def _openai_tool_calls(message: dict) -> tuple:
    calls = []
    for item in message.get("tool_calls") or []:
        function = item.get("function") or {}
        raw = function.get("arguments") or "{}"
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            args = {}
        if not isinstance(args, dict):
            args = {}
        calls.append((str(item.get("id") or ""), str(function.get("name") or ""), args))
    return tuple(calls)


def _chat_messages(messages: list[Message]) -> list[dict]:
    """Text-protocol tool turns stay role=user. Native tool turns keep role=tool."""
    out: list[dict] = []
    for message in messages:
        if message.tool_calls:
            out.append(
                {
                    "role": "assistant",
                    "content": message.content or None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                        for call_id, name, args in message.tool_calls
                    ],
                }
            )
            continue
        if message.role == "tool" and message.tool_call_id:
            out.append({"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content})
            continue
        if message.role == "assistant":
            role, content = "assistant", message.content
        elif message.role == "tool":
            role, content = "user", f"TOOL RESULT {message.name}\n{message.content}".strip()
        elif message.role == "system":
            role, content = "system", message.content
        else:
            role, content = "user", message.content
        if out and out[-1].get("role") == role and role in {"system", "user"} and "tool_calls" not in out[-1]:
            out[-1]["content"] += "\n\n" + content
        else:
            out.append({"role": role, "content": content})
    return out


def _anthropic_turns(messages: list[Message]) -> tuple[str, list[dict]]:
    system, plain = _dialog(messages)
    if not any(message.tool_calls or message.tool_call_id for message in messages):
        return system, [{"role": role, "content": text} for role, text in plain]
    turns: list[dict] = []
    for message in messages:
        if message.role == "system":
            continue
        if message.tool_calls:
            content = []
            if message.content:
                content.append({"type": "text", "text": message.content})
            for call_id, name, args in message.tool_calls:
                content.append({"type": "tool_use", "id": call_id, "name": name, "input": args})
            _append_content(turns, "assistant", content)
            continue
        if message.role == "tool" and message.tool_call_id:
            block = {"type": "tool_result", "tool_use_id": message.tool_call_id, "content": message.content}
            _append_content(turns, "user", [block])
            continue
        role = "assistant" if message.role == "assistant" else "user"
        text = message.content if message.role != "tool" else f"TOOL RESULT {message.name}\n{message.content}"
        _append_content(turns, role, text)
    if not turns or turns[0]["role"] != "user":
        turns.insert(0, {"role": "user", "content": "(start)"})
    return system, turns


def _gemini_turns(messages: list[Message]) -> tuple[str, list[dict]]:
    system, _plain = _dialog(messages, assistant_role="model")
    turns: list[dict] = []
    for message in messages:
        if message.role == "system":
            continue
        if message.tool_calls:
            parts = [{"functionCall": {"name": name, "args": args}} for _call_id, name, args in message.tool_calls]
            _append_parts(turns, "model", parts)
            continue
        if message.role == "tool" and message.tool_call_id:
            part = {"functionResponse": {"name": message.name or message.tool_call_id, "response": {"result": message.content}}}
            _append_parts(turns, "user", [part])
            continue
        role = "model" if message.role == "assistant" else "user"
        text = message.content if message.role != "tool" else f"TOOL RESULT {message.name}\n{message.content}"
        _append_parts(turns, role, [{"text": text}])
    if not turns or turns[0]["role"] != "user":
        turns.insert(0, {"role": "user", "parts": [{"text": "(start)"}]})
    return system, turns


def _append_content(turns: list[dict], role: str, content) -> None:
    if turns and turns[-1]["role"] == role and isinstance(content, str) and isinstance(turns[-1]["content"], str):
        turns[-1]["content"] += "\n\n" + content
        return
    if turns and turns[-1]["role"] == role and isinstance(content, list) and isinstance(turns[-1]["content"], list):
        turns[-1]["content"].extend(content)
        return
    turns.append({"role": role, "content": content})


def _append_parts(turns: list[dict], role: str, parts: list) -> None:
    if turns and turns[-1]["role"] == role:
        turns[-1]["parts"].extend(parts)
        return
    turns.append({"role": role, "parts": parts})


def _dialog(messages: list[Message], assistant_role: str = "assistant") -> tuple[str, list[tuple[str, str]]]:
    system_chunks: list[str] = []
    turns: list[tuple[str, str]] = []
    for message in messages:
        if message.role == "system":
            system_chunks.append(message.content)
            continue
        if message.role == "assistant":
            role, text = assistant_role, message.content
        elif message.role == "tool":
            role, text = "user", f"TOOL RESULT {message.name}\n{message.content}".strip()
        else:
            role, text = "user", message.content
        if turns and turns[-1][0] == role:
            turns[-1] = (role, turns[-1][1] + "\n\n" + text)
        else:
            turns.append((role, text))
    if not turns or turns[0][0] != "user":
        turns.insert(0, ("user", "(start)"))
    return "\n\n".join(system_chunks), turns
