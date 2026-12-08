"""Small builders shared by tests. Not collected by unittest."""

from pathlib import Path

from lst_kit.agent import Worker
from lst_kit.approval import ApprovalGate
from lst_kit.provider import MockProvider
from lst_kit.skills import SkillIndex
from lst_kit.usage import UsageLog


def make_worker(name, replies, workspace: Path, model="test-model", usage=None, gate=None, **kwargs):
    if usage is None:
        usage = UsageLog(None)
    if gate is None:
        gate = ApprovalGate(lambda risk, detail: False)
    return Worker(
        name=name,
        provider=MockProvider(list(replies)),
        model=model,
        workspace=workspace,
        skills=kwargs.get("skills", SkillIndex(())),
        gate=gate,
        usage=usage,
        cheap_provider=kwargs.get("cheap_provider"),
        cheap_model=kwargs.get("cheap_model"),
        peers=kwargs.get("peers", ()),
        max_steps=kwargs.get("max_steps", 6),
        temperature=0,
    )
