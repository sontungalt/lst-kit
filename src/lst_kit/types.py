"""Shared records. No behavior."""

from dataclasses import dataclass


class HarnessError(Exception):
    """A problem the user can fix: config, network, or a bad model reply."""

    def __init__(self, message: str, *, retry: bool = False):
        super().__init__(message)
        self.retry = retry


class ProviderHTTPError(HarnessError):
    def __init__(self, message: str, *, status: int, retry: bool = False):
        super().__init__(message, retry=retry)
        self.status = status


@dataclass
class Message:
    role: str
    content: str
    name: str = ""
    tool_call_id: str = ""
    tool_calls: tuple = ()
    response_items: tuple[dict, ...] = ()


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    estimated: bool = False


@dataclass
class Completion:
    text: str
    usage: Usage
    model: str
    provider: str
    tool_calls: tuple = ()
    response_items: tuple[dict, ...] = ()
