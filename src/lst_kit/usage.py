"""Append-only token log for one run."""

import json
import time
import uuid
from pathlib import Path
from threading import Lock

from lst_kit.compress import Compressed
from lst_kit.credentials import CredentialFilter
from lst_kit.types import Completion


class UsageLog:
    def __init__(
        self, path: Path | None, run_id: str | None = None, *, credentials: CredentialFilter | None = None,
    ):
        self.path = path
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.events: list[dict] = []
        self._lock = Lock()
        self.credentials = credentials or CredentialFilter()

    def record_completion(self, agent: str, completion: Completion, route: str) -> None:
        self._add(
            {
                "kind": "completion",
                "agent": agent,
                "provider": completion.provider,
                "model": completion.model,
                "route": route,
                "input_tokens": completion.usage.input_tokens,
                "output_tokens": completion.usage.output_tokens,
                "cached_tokens": completion.usage.cached_tokens,
                "cache_write_tokens": completion.usage.cache_write_tokens,
                "estimated": completion.usage.estimated,
            }
        )

    def record_compression(self, agent: str, item: Compressed) -> None:
        self._add(
            {
                "kind": "compression",
                "agent": agent,
                "before_chars": item.before_chars,
                "after_chars": item.after_chars,
                "saved_chars": item.saved_chars,
            }
        )

    def record_noop(self, agent: str, verb: str) -> None:
        self._add({"kind": "approved_noop", "agent": agent, "verb": verb})

    def totals(self) -> dict:
        input_tokens = output_tokens = cached_tokens = before = after = 0
        for event in self.events:
            if event["kind"] == "completion":
                input_tokens += event["input_tokens"]
                output_tokens += event["output_tokens"]
                cached_tokens += event["cached_tokens"]
            elif event["kind"] == "compression":
                before += event["before_chars"]
                after += event["after_chars"]
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_tokens": cached_tokens,
            "before_chars": before,
            "after_chars": after,
            "saved_chars": max(0, before - after),
        }

    def render(self) -> str:
        totals = self.totals()
        lines = [f"run {self.run_id}"]
        for event in self.events:
            if event["kind"] != "completion":
                continue
            lines.append(
                f"  {event['agent']} {event['provider']}/{event['model']} "
                f"route {event['route']} "
                f"in {event['input_tokens']} out {event['output_tokens']} "
                f"cached {event['cached_tokens']}"
            )
        lines.append(
            f"  compression {totals['before_chars']} -> {totals['after_chars']} chars "
            f"(saved {totals['saved_chars']})"
        )
        estimated = any(event.get("estimated") for event in self.events if event["kind"] == "completion")
        suffix = " (estimated)" if estimated else ""
        lines.append(
            f"  tokens in {totals['input_tokens']} out {totals['output_tokens']} "
            f"cached {totals['cached_tokens']}{suffix}"
        )
        return "\n".join(lines)

    def _add(self, event: dict) -> None:
        # Field names and event kinds are fixed by this module, never supplied by a model.
        row = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "run_id": self.credentials.text(self.run_id),
            **{key: value if key == "kind" else self.credentials.data(value) for key, value in event.items()},
        }
        with self._lock:
            self.events.append(row)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")
