"""OpenAI Responses wire format and stateless tool-call history."""

import json
from functools import cache
from http.client import HTTPException

from lst_kit.meter import bundled_prices_path, load_prices
from lst_kit.types import Completion, HarnessError, Message, Usage


@cache
def registered_models() -> frozenset[str]:
    return frozenset(load_prices(bundled_prices_path()))


def responses_payload(messages: list[Message], *, model: str, max_tokens: int, tools: list | None) -> dict:
    items = []
    for message in messages:
        if message.response_items:
            items.extend(message.response_items)
        elif message.role == "tool" and message.tool_call_id:
            items.append({"type": "function_call_output", "call_id": message.tool_call_id, "output": message.content})
        else:
            role, content = message.role, message.content
            if role == "tool":
                role, content = "user", f"TOOL RESULT {message.name}\n{content}".strip()
            if content or not message.tool_calls:
                items.append({"role": role, "content": content})
            for call_id, name, args in message.tool_calls:
                items.append({"type": "function_call", "call_id": call_id, "name": name, "arguments": json.dumps(args)})
    # Reasoning models may reject temperature and need their reasoning items replayed with tool results.
    payload = {
        "model": model,
        "input": items,
        "max_output_tokens": max_tokens,
        "store": False,
        "include": ["reasoning.encrypted_content"],
    }
    if tools:
        payload["tools"] = [{**tool, "type": "function", "strict": False} for tool in tools]
    return payload


def completion_from_responses(data: dict, *, model: str, provider: str) -> Completion:
    if data.get("status") in {"failed", "incomplete", "cancelled"}:
        raise HarnessError(f"{provider} Responses request {data['status']}")
    output = data.get("output")
    if not isinstance(output, list):
        raise HarnessError(f"unexpected Responses reply from {provider}")
    text, calls = [], []
    for item in output:
        if item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "output_text":
                    text.append(part.get("text", ""))
                elif part.get("type") == "refusal":
                    text.append(part.get("refusal", ""))
        elif item.get("type") == "function_call":
            try:
                args = json.loads(item["arguments"])
                call_id, name = item["call_id"], item["name"]
            except (TypeError, ValueError, KeyError):
                raise HarnessError(f"invalid Responses tool call from {provider}") from None
            if not call_id or not name or not isinstance(args, dict):
                raise HarnessError(f"invalid Responses tool call from {provider}")
            calls.append((call_id, name, args))
    usage = data.get("usage") or {}
    details = usage.get("input_tokens_details") or {}
    return Completion(
        text="".join(text), model=model, provider=provider, tool_calls=tuple(calls),
        usage=Usage(
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            cached_tokens=int(details.get("cached_tokens") or 0),
        ),
        response_items=tuple(output),
    )


def consume_responses_sse(lines, *, model: str, provider: str, on_delta) -> Completion:
    saw_delta = False
    try:
        for raw_line in lines:
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            if line[5:].strip() == "[DONE]":
                break
            event = json.loads(line[5:])
            kind = event.get("type")
            if kind == "response.output_text.delta":
                saw_delta = True
                if on_delta is not None:
                    on_delta(event["delta"])
            elif kind == "response.completed":
                return completion_from_responses(event["response"], model=model, provider=provider)
            elif kind in {"error", "response.failed", "response.incomplete"}:
                raise HarnessError(f"{provider} Responses stream {kind.removeprefix('response.')}")
    except (OSError, HTTPException, ValueError, KeyError) as exc:
        raise HarnessError(f"{provider} Responses stream interrupted", retry=not saw_delta) from exc
    raise HarnessError(f"{provider} Responses stream ended before completion", retry=not saw_delta)
