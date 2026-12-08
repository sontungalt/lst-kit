"""One complete() method. Adapters speak HTTP. The mock speaks a list of replies."""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Protocol

from lst_kit.types import Completion, HarnessError, Message, Usage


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
    ) -> Completion: ...


_RETRY_HTTP = {429, 502, 503, 504}

# Anthropic rejects cache_control on a short prefix. 4000 chars is about 1000 tokens.
_CACHE_MIN_CHARS = 4000
_ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    with _open(url, payload, headers, timeout) as response:
        raw = response.read().decode()
    return _decode_json(url, raw)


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
    return HarnessError(f"could not reach {host}: {reason}", retry=True)


def _open(url: str, payload: dict, headers: dict, timeout: float, attempts: int = 2):
    """POST once, and once more on a timeout, a refused connection, or 429/502/503/504."""
    body = json.dumps(payload).encode()
    last = HarnessError(f"could not reach {_public_url(url)}", retry=False)
    for attempt in range(attempts):
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:800]
            last = HarnessError(
                f"{_public_url(url)} returned {exc.code}: {detail}",
                retry=exc.code in _RETRY_HTTP,
            )
        except urllib.error.URLError as exc:
            last = explain_url_error(url, exc)
        if not last.retry or attempt + 1 == attempts:
            raise last
        time.sleep(0.2)
    raise last


def openai_payload(messages: list[Message], *, model: str, temperature: float, max_tokens: int) -> dict:
    return {
        "model": model,
        "messages": _chat_messages(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }


def anthropic_payload(
    messages: list[Message],
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    cache_prefix: bool,
) -> dict:
    system_text, turns = _dialog(messages)
    payload: dict = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": role, "content": text} for role, text in turns],
    }
    if not system_text:
        return payload
    if cache_prefix and len(system_text) >= _CACHE_MIN_CHARS:
        payload["system"] = [
            {"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}
        ]
    else:
        payload["system"] = system_text
    return payload


def gemini_payload(messages: list[Message], *, temperature: float, max_tokens: int) -> dict:
    system_text, turns = _dialog(messages, assistant_role="model")
    payload: dict = {
        "contents": [{"role": role, "parts": [{"text": text}]} for role, text in turns],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
    }
    if system_text:
        payload["systemInstruction"] = {"parts": [{"text": system_text}]}
    return payload


def completion_from_openai(data: dict, *, model: str, provider: str) -> Completion:
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise HarnessError(f"unexpected response from {provider}") from exc
    usage = data.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens") or usage.get("cache_read_input_tokens") or 0
    return Completion(
        text=_text_content(message.get("content")),
        model=model,
        provider=provider,
        usage=Usage(
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            cached_tokens=int(cached or 0),
        ),
    )


def completion_from_anthropic(data: dict, *, model: str, provider: str) -> Completion:
    blocks = data.get("content") or []
    text = "".join(block.get("text", "") for block in blocks if isinstance(block, dict))
    usage = data.get("usage") or {}
    return Completion(
        text=text,
        model=model,
        provider=provider,
        usage=Usage(
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            cached_tokens=int(usage.get("cache_read_input_tokens") or 0),
        ),
    )


def completion_from_gemini(data: dict, *, model: str, provider: str) -> Completion:
    try:
        parts = data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError) as exc:
        raise HarnessError(f"unexpected response from {provider}") from exc
    text = "".join(part.get("text", "") for part in parts if isinstance(part, dict))
    meta = data.get("usageMetadata") or {}
    return Completion(
        text=text,
        model=model,
        provider=provider,
        usage=Usage(
            input_tokens=int(meta.get("promptTokenCount") or 0),
            output_tokens=int(meta.get("candidatesTokenCount") or 0),
            cached_tokens=int(meta.get("cachedContentTokenCount") or 0),
        ),
    )


class OpenAICompatProvider:
    """Chat completions. Covers Ollama, LM Studio, llama.cpp, vLLM, OpenRouter, Groq, xAI, OpenAI."""

    def __init__(
        self,
        name: str,
        base_url: str,
        *,
        api_key: str | None = None,
        api_key_env: str = "",
        timeout: float = 120,
    ):
        self.name = name
        self.base_url = base_url.rstrip("/")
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
    ) -> Completion:
        del cache_prefix  # These servers cache a stable prefix on their own.
        self._require_key()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = self.base_url + "/chat/completions"
        payload = openai_payload(messages, model=model, temperature=temperature, max_tokens=max_tokens)
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        try:
            response = self._open_chat(url, payload, headers)
        except HarnessError as exc:
            if not stream or "returned 400" not in str(exc):
                raise
            payload.pop("stream", None)
            payload.pop("stream_options", None)
            response = self._open_chat(url, payload, headers)
            stream = False
        with response:
            if not stream:
                completion = completion_from_openai(
                    _decode_json(url, response.read().decode()),
                    model=model,
                    provider=self.name,
                )
            else:
                completion = _read_openai_body(
                    response,
                    url=url,
                    model=model,
                    provider=self.name,
                    on_delta=on_delta,
                )
        if completion.usage.estimated:
            prompt = "\n".join(message.content for message in messages)
            completion.usage.input_tokens = max(1, len(prompt) // 4)
        return completion

    def _open_chat(self, url: str, payload: dict, headers: dict):
        try:
            return _open(url, payload, headers, self.timeout)
        except HarnessError as exc:
            raise self._hint(exc) from exc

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
        )
        headers = {
            "content-type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        data = post_json(_ANTHROPIC_URL, payload, headers, self.timeout)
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
    ) -> Completion:
        del cache_prefix, stream, on_delta  # Record cachedContentTokenCount when the API sends it.
        if not self.api_key:
            raise HarnessError(f"{self.name} needs {self.api_key_env} in the environment")
        payload = gemini_payload(messages, temperature=temperature, max_tokens=max_tokens)
        safe_model = urllib.parse.quote(model, safe="")
        url = _GEMINI_URL.format(model=safe_model)
        url = url + "?key=" + urllib.parse.quote(self.api_key, safe="")
        data = post_json(url, payload, {"Content-Type": "application/json"}, self.timeout)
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
    ) -> Completion:
        del temperature, max_tokens, stream, on_delta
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


def _read_openai_body(response, *, url: str, model: str, provider: str, on_delta) -> Completion:
    ctype = (response.headers.get("Content-Type") or "").lower()
    if "text/event-stream" in ctype:
        lines = (raw.decode(errors="replace") for raw in response)
        return _consume_sse(lines, model=model, provider=provider, on_delta=on_delta)
    raw = response.read().decode()
    if raw.lstrip().startswith("data:"):
        return _consume_sse(raw.splitlines(), model=model, provider=provider, on_delta=on_delta)
    return completion_from_openai(_decode_json(url, raw), model=model, provider=provider)


def _consume_sse(lines, *, model: str, provider: str, on_delta) -> Completion:
    parts: list[str] = []
    usage = Usage()
    saw_usage = False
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
            )
    text = "".join(parts)
    if not saw_usage:
        usage = Usage(output_tokens=max(1, len(text) // 4) if text else 0, estimated=True)
    return Completion(text=text, usage=usage, model=model, provider=provider)


def _public_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _text_content(content) -> str:
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content or ""


def _chat_messages(messages: list[Message]) -> list[dict]:
    """User and tool turns are both role=user. Small local servers reject role=tool."""
    out: list[dict] = []
    for message in messages:
        if message.role == "assistant":
            role, content = "assistant", message.content
        elif message.role == "tool":
            role, content = "user", f"TOOL RESULT {message.name}\n{message.content}".strip()
        elif message.role == "system":
            role, content = "system", message.content
        else:
            role, content = "user", message.content
        if out and out[-1]["role"] == role and role in {"system", "user"}:
            out[-1]["content"] += "\n\n" + content
        else:
            out.append({"role": role, "content": content})
    return out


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
