"""Keep the cached prefix stable, and say when it moved.

The checks follow langchain-ai/design-agent (Apache-2.0): no clock in the
system prompt, a breakpoint on the tools as well as the system text, and a
warning when that prefix changes between calls. This file is not their code.
"""

import hashlib
import json
from collections import OrderedDict


def with_date(task: str, today: str) -> str:
    """The date sits on the user turn so the system prefix can stay cached."""
    if task.startswith("Today is "):
        return task
    return f"Today is {today}.\n{task}"


def prefix_fingerprint(system: str, tools: list | None) -> dict[str, str]:
    return {
        "system": _digest(system),
        "tools": _digest(tools or []),
    }


class PrefixWatch:
    """Warn when the system text or the tool list changes inside one conversation."""

    def __init__(self) -> None:
        self._last: OrderedDict[str, dict[str, str]] = OrderedDict()
        self.warnings: list[str] = []

    def observe(self, key: str, system: str, tools: list | None) -> list[str]:
        current = prefix_fingerprint(system, tools)
        previous = self._last.pop(key, None)
        self._last[key] = current
        if previous is None:
            return []
        changed = [part for part in ("system", "tools") if current[part] != previous[part]]
        if changed:
            warning = f"prefix changed for {key}: {', '.join(changed)}"
            self.warnings.append(warning)
        return changed


def _digest(value) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]
