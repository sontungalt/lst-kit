"""Shrink tool output and old turns before they go back to the model."""

import re
from dataclasses import replace

from lst_kit.types import Message

# CSI color and cursor sequences. Build logs are full of these.
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_ERROR = re.compile(
    r"(traceback|\bexception\b|\berror\b|\bfatal\b|\bfailed\b|\bpanic\b)",
    re.I,
)


def strip_ansi(text: str) -> str:
    return _ANSI.sub("", text)


def estimate_tokens(messages: list[Message]) -> int:
    """Rough count. Used only to decide when to trim, not for billing."""
    return sum(len(message.content) for message in messages) // 4


class Compressed:
    def __init__(self, text: str, before_chars: int, after_chars: int):
        self.text = text
        self.before_chars = before_chars
        self.after_chars = after_chars

    @property
    def saved_chars(self) -> int:
        return max(0, self.before_chars - self.after_chars)

    @property
    def saved_tokens_estimate(self) -> int:
        return self.saved_chars // 4


def compress_tool_output(
    text: str,
    *,
    max_lines: int = 80,
    head_lines: int = 24,
    tail_lines: int = 16,
) -> Compressed:
    """Strip ANSI, collapse repeated lines, then keep the head, tail, and errors."""
    before = len(text)
    cleaned = strip_ansi(text).replace("\r\n", "\n").replace("\r", "\n")
    if cleaned.endswith("\n"):
        cleaned = cleaned[:-1]
    if not cleaned:
        return Compressed("", before, 0)

    lines = _dedupe(cleaned.split("\n"))
    if len(lines) > max_lines:
        lines = _head_tail_errors(lines, head_lines, tail_lines, max_lines)
    rendered = "\n".join(lines)
    return Compressed(rendered, before, len(rendered))


def trim_messages(messages: list[Message], budget_tokens: int, *, tail: int = 4) -> list[Message]:
    """Drop the middle of a long transcript and leave a short extractive note."""
    if budget_tokens < 1 or estimate_tokens(messages) <= budget_tokens:
        return list(messages)

    system = [message for message in messages if message.role == "system"]
    rest = [message for message in messages if message.role != "system"]
    if len(rest) <= tail + 1:
        return _fit(system + rest, budget_tokens)

    start = _tool_turn_start(rest, len(rest) - tail) if tail > 0 else 1
    if start <= 1:
        return _fit(system + rest, budget_tokens)
    middle = rest[1:start]
    notes = [_one_line(message) for message in middle[:30]]
    if len(middle) > 30:
        notes.append(f"- ... {len(middle) - 30} more messages")
    summary = Message("user", "[earlier context summarized]\n" + "\n".join(notes))
    return _fit(system + rest[:1] + [summary] + rest[start:], budget_tokens)


def _tool_turn_start(messages: list[Message], index: int) -> int:
    # Keep the calling assistant turn with its native tool results.
    while index > 0 and messages[index].tool_call_id:
        index -= 1
    return index


def _dedupe(lines: list[str]) -> list[str]:
    collapsed: list[tuple[str, int]] = []
    for line in lines:
        if collapsed and collapsed[-1][0] == line:
            text, count = collapsed[-1]
            collapsed[-1] = (text, count + 1)
        else:
            collapsed.append((line, 1))
    rendered = []
    for text, count in collapsed:
        if count == 1:
            rendered.append(text)
        else:
            rendered.append(f"{text}  (repeated {count} times)")
    return rendered


def _head_tail_errors(
    lines: list[str], head_lines: int, tail_lines: int, max_lines: int
) -> list[str]:
    if head_lines + tail_lines >= max_lines:
        head_lines = max(1, max_lines // 3)
        tail_lines = max(1, max_lines // 3)
    head_lines = min(head_lines, len(lines))
    tail_lines = min(tail_lines, max(0, len(lines) - head_lines))
    head = lines[:head_lines]
    tail = lines[-tail_lines:] if tail_lines else []
    middle = lines[head_lines : len(lines) - tail_lines if tail_lines else len(lines)]
    errors = [line for line in middle if _ERROR.search(line)]
    room = max(1, max_lines - len(head) - len(tail))
    kept = errors[:room]
    omitted = max(0, len(middle) - len(kept))
    marker = [f"... [omitted {omitted} lines] ..."] if omitted else []
    return head + marker + kept + tail


def _one_line(message: Message) -> str:
    raw = message.content.strip().splitlines()
    line = " ".join(raw[0].split()) if raw else ""
    if len(line) > 160:
        line = line[:157] + "..."
    label = message.name or message.role
    return f"- {label}: {line}"


def _fit(messages: list[Message], budget_tokens: int) -> list[Message]:
    if estimate_tokens(messages) <= budget_tokens:
        return messages
    shrunk = []
    for message in messages:
        if message.role != "system" and not message.response_items and len(message.content) > 500:
            shrunk.append(replace(message, content=message.content[:500] + "\n[truncated]"))
        else:
            shrunk.append(message)
    if estimate_tokens(shrunk) <= budget_tokens:
        return shrunk
    system = [message for message in shrunk if message.role == "system"]
    rest = [message for message in shrunk if message.role != "system"]
    if len(rest) <= 2:
        return system + rest
    start = _tool_turn_start(rest, len(rest) - 1)
    if start <= 1:
        return system + rest
    note = Message("user", "[earlier context summarized]\nkept the latest turn")
    return system + [rest[0], note] + rest[start:]
