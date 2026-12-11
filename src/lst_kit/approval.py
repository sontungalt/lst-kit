"""Apply the selected approval policy to recognized side effects."""

import json
import re
from collections.abc import Callable

from lst_kit.credentials import CredentialFilter

# First match wins. These are the commands v0.1 treats as side effects.
_SHELL_RISKS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bgit\s+push\b", re.I), "publish"),
    (re.compile(r"\b(npm|pnpm|yarn|bun)\s+publish\b", re.I), "publish"),
    (re.compile(r"\bgh\s+release\s+create\b", re.I), "publish"),
    (re.compile(r"\brojo\s+upload\b", re.I), "publish"),
    (re.compile(r"\b(sendmail|mailx|mutt)\b", re.I), "send"),
    (
        re.compile(
            r"\bcurl\b.*\b(discord\.com/api/webhooks|hooks\.slack\.com|api\.telegram\.org)\b",
            re.I,
        ),
        "send",
    ),
    (re.compile(r"\bstripe\b", re.I), "buy"),
    (
        re.compile(r"\brm\b|\brmdir\b|\bunlink\b|\bdel\b|\berase\b|\bgit\s+clean\b", re.I),
        "delete",
    ),
)

_RISKY_TOOLS = {"send", "buy", "delete", "publish"}


def _command_line(args: dict) -> str:
    argv = args.get("argv")
    if isinstance(argv, list):
        return " ".join(str(part) for part in argv)
    command = args.get("command", args.get("cmd", ""))
    if isinstance(command, list):
        return " ".join(str(part) for part in command)
    return str(command)


def explicit_yes(answer: str) -> bool:
    """True only for the word yes. 'y' and 'ok' are not approval."""
    return answer.strip().lower() == "yes"


def prompt_yes(risk: str, detail: str) -> bool:
    print(f"\nApproval needed ({risk})")
    print(detail)
    try:
        answer = input("Type yes to allow, anything else to block: ")
    except EOFError:
        return False
    return explicit_yes(answer)


def classify_risk(tool: str, args: dict) -> str | None:
    """Return send, buy, delete, publish, or None when the call is ordinary work."""
    name = tool.lower()
    if name in _RISKY_TOOLS:
        return name
    if name != "run_terminal":
        return None
    command = _command_line(args)
    for pattern, risk in _SHELL_RISKS:
        if pattern.search(command):
            return risk
    return None


class ApprovalGate:
    def __init__(
        self, decider: Callable[[str, str], bool] | None = None, *,
        always_allow: bool = False, credentials: CredentialFilter | None = None,
    ):
        self.decider = decider if decider is not None else prompt_yes
        self.always_allow = always_allow
        self.credentials = credentials or CredentialFilter()
        self.decisions: list[tuple[str, str, bool]] = []

    def allow(self, tool: str, args: dict) -> bool:
        risk = classify_risk(tool, args)
        if risk is None:
            return True
        detail = json.dumps(self.credentials.data(args), sort_keys=True, default=str)[:500]
        allowed = self.always_allow or self.decider(risk, detail) is True
        self.decisions.append((risk, detail, allowed))
        return allowed
