"""A small agent harness for any model, including local ones."""

__version__ = "0.1.0"

from anyharness.agent import Worker
from anyharness.approval import ApprovalGate
from anyharness.orchestrator import Orchestrator
from anyharness.provider import MockProvider
from anyharness.skills import load_skills

__all__ = [
    "ApprovalGate",
    "MockProvider",
    "Orchestrator",
    "Worker",
    "load_skills",
    "__version__",
]
