"""Who gets woken, and what waits for the next wake.

The split follows langchain-ai/design-agent (Apache-2.0): results, failures,
and approvals are NOW; progress notes are NEXT and ride along with the next
wake. NOW events that land within a few seconds share one wake-up. A `[quiet]`
reply posts nothing. This file is not their code.
"""

from dataclasses import dataclass

COALESCE_SECONDS = 5.0
_NOW = {"result", "failure", "approval", "escalate"}


def is_quiet(text: str) -> bool:
    body = text.strip()
    if not body:
        return False
    return body.splitlines()[0].strip().lower() == "[quiet]"


@dataclass
class Notice:
    kind: str
    body: str
    at: float


class Attention:
    def __init__(self, coalesce_seconds: float = COALESCE_SECONDS):
        self.coalesce_seconds = coalesce_seconds
        self.now: list[Notice] = []
        self.held: list[Notice] = []
        self.wake_at: float | None = None

    def add(self, kind: str, body: str, at: float) -> None:
        if is_quiet(body):
            return
        notice = Notice(kind, body, at)
        if kind in _NOW:
            self.now.append(notice)
            if self.wake_at is None:
                self.wake_at = at + self.coalesce_seconds
        else:
            self.held.append(notice)

    def due(self, at: float) -> list[Notice] | None:
        if self.wake_at is None or at < self.wake_at:
            return None
        batch = [*self.now, *self.held]
        self.now = []
        self.held = []
        self.wake_at = None
        return batch


def render_wake(batch: list[Notice]) -> str:
    return "\n\n".join(notice.body for notice in batch if notice.body)
