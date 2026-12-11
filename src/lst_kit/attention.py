"""Who gets woken, and what waits for the next wake.

The split follows langchain-ai/design-agent (Apache-2.0): results, failures,
and approvals are NOW; progress notes are NEXT and ride along with the next
wake. NOW events that land within a few seconds share one wake-up. Urgent
notices each get an immediate wake. A `[quiet]` reply posts nothing.
"""

from collections import deque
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
    urgent: bool = False


class Attention:
    def __init__(self, coalesce_seconds: float = COALESCE_SECONDS):
        self.coalesce_seconds = coalesce_seconds
        self.now: list[Notice] = []
        self.held: list[Notice] = []
        self._urgent: deque[Notice] = deque()
        self._batch_at: float | None = None

    @property
    def wake_at(self) -> float | None:
        if not self._urgent:
            return self._batch_at
        urgent_at = self._urgent[0].at
        return urgent_at if self._batch_at is None else min(urgent_at, self._batch_at)

    def add(self, kind: str, body: str, at: float, *, urgent: bool = False) -> None:
        """Queue a notice at its arrival time. Urgent notices bypass NOW and NEXT."""
        if is_quiet(body):
            return
        notice = Notice(kind, body, at, urgent)
        if urgent:
            self._urgent.append(notice)
        elif kind in _NOW:
            self.now.append(notice)
            if self._batch_at is None:
                self._batch_at = at + self.coalesce_seconds
        else:
            self.held.append(notice)

    def due(self, at: float) -> list[Notice] | None:
        if self._urgent and self._urgent[0].at <= at:
            return [self._urgent.popleft()]
        if self._batch_at is None or at < self._batch_at:
            return None
        batch = [*self.now, *self.held]
        self.now = []
        self.held = []
        self._batch_at = None
        return batch


def render_wake(batch: list[Notice]) -> str:
    return "\n\n".join(notice.body for notice in batch if notice.body)
