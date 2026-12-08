"""Shared records. No behavior."""

from dataclasses import dataclass


class HarnessError(Exception):
    """A problem the user can fix: config, network, or a bad model reply."""


@dataclass
class Message:
    role: str
    content: str
    name: str = ""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class Completion:
    text: str
    usage: Usage
    model: str
    provider: str
