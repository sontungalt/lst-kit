"""One complete() method. Adapters speak HTTP. The mock speaks a list of replies."""

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Protocol

from anyharness.types import Completion, HarnessError, Message, Usage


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
    ) -> Completion: ...

# Anthropic rejects cache_control on a short prefix. 4000 chars is about 1000 tokens.
_CACHE_MIN_CHARS = 4000
_ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    body = json.dumps(payload).encode()
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:800]
        raise HarnessError(f"{_public_url(url)} returned {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise HarnessError(f"could not reach {_public_url(url)}: {exc.reason}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HarnessError(f"{_public_url(url)} returned non-json") from exc
    if not isinstance(data, dict):
        raise HarnessError(f"{_public_url(url)} returned a non-object")
    return data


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
    ) -> Completion:
        del cache_prefix  # These servers cache a stable prefix on their own.
        self._require_key()
        payload = openai_payload(messages, model=model, temperature=temperature, max_tokens=max_tokens)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = post_json(self.base_url + "/chat/completions", payload, headers, self.timeout)
        return completion_from_openai(data, model=model, provider=self.name)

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
    ) -> Completion:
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
    ) -> Completion:
        del cache_prefix  # Record cachedContentTokenCount when the API sends it.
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
    ) -> Completion:
        del temperature, max_tokens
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
