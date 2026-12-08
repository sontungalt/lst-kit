"""One worker. It loops on a text tool protocol every model can type."""

import json
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from lst_kit.approval import ApprovalGate
from lst_kit.compress import Compressed, compress_tool_output, trim_messages
from lst_kit.provider import Provider
from lst_kit.route import route_task
from lst_kit.skills import SkillIndex
from lst_kit.types import HarnessError, Message
from lst_kit.usage import UsageLog

_FENCE = re.compile(r"```[A-Za-z0-9_+-]*")
_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]+")


@dataclass
class Final:
    text: str


@dataclass
class ToolCall:
    name: str
    args: dict


@dataclass
class ParseProblem:
    text: str


@dataclass
class WorkerResult:
    ok: bool
    text: str
    kind: str


def parse_action(text: str) -> Final | ToolCall | ParseProblem:
    """First FINAL or TOOL wins. A reply with neither is a final answer."""
    lines = _FENCE.sub("", text).replace("```", "").splitlines()
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped == "FINAL":
            return Final("\n".join(lines[index + 1 :]).strip())
        if stripped.startswith("FINAL:"):
            extra = "\n".join(lines[index + 1 :]).strip()
            body = stripped[6:].strip()
            return Final(body if not extra else f"{body}\n{extra}".strip())
        if not stripped.startswith("TOOL "):
            continue
        name = stripped.split(None, 1)[1].strip()
        if not _TOOL_NAME.fullmatch(name):
            return ParseProblem(f"ERROR: bad tool name {name!r}")
        rest = "\n".join(lines[index + 1 :]).lstrip()
        if not rest.startswith("ARGS"):
            return ParseProblem("ERROR: TOOL needs an ARGS line with one JSON object")
        raw = rest[4:].lstrip()
        try:
            args, _ = json.JSONDecoder().raw_decode(raw)
        except json.JSONDecodeError:
            return ParseProblem("ERROR: ARGS must be one JSON object")
        if not isinstance(args, dict):
            return ParseProblem("ERROR: ARGS must be a JSON object")
        return ToolCall(name, args)
    return Final(text.strip())


def system_prompt(skills: SkillIndex, peers: list[str]) -> str:
    peer_line = ", ".join(peers) if peers else "(none)"
    catalog = skills.catalog() or "(none)"
    return f"""You are a worker in a small game-dev harness. Use a tool, or finish.

Tools, as exactly two lines and no markdown fence:
TOOL <name>
ARGS <one json object>

Tools:
- list_dir {{"path": "."}}
- read_file {{"path": "src/main.luau"}}
- write_file {{"path": "src/main.luau", "content": "..."}}
- run_terminal {{"command": "selene src"}}
- load_skill {{"name": "roblox-rojo"}}
- send {{"to": "...", "body": "..."}}
- buy {{"item": "...", "amount": "..."}}
- delete {{"path": "file.txt"}}
- publish {{"target": "..."}}

send, buy, delete, and publish do nothing unless a human types yes.

Other workers: {peer_line}

Skills (names only; call load_skill before using one):
{catalog}

When you are finished, reply:
FINAL
<answer>

Inside FINAL:
- ask one other worker with `ASK <worker>: <question>`
- give up on this step with `FAIL: <reason>`
- otherwise write the answer

Do not invent tool results.
"""


@dataclass
class Worker:
    name: str
    provider: Provider
    model: str
    workspace: Path
    skills: SkillIndex
    gate: ApprovalGate
    usage: UsageLog
    cheap_provider: Provider | None = None
    cheap_model: str | None = None
    peers: tuple[str, ...] = ()
    max_steps: int = 6
    temperature: float = 0.2
    max_tokens: int = 1024
    context_budget: int = 6000
    stream: bool = False
    on_delta: Callable[[str], None] | None = None

    def run(self, task: str) -> WorkerResult:
        provider, model, route = self._pick(task)
        messages = [
            Message("system", system_prompt(self.skills, list(self.peers))),
            Message("user", task),
        ]
        tools = Toolbox(Path(self.workspace), self.skills, self.gate, self.usage, self.name)
        for _ in range(self.max_steps):
            messages = trim_messages(messages, self.context_budget)
            try:
                completion = provider.complete(
                    messages,
                    model=model,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    cache_prefix=True,
                    stream=self.stream,
                    on_delta=self.on_delta,
                )
            except HarnessError as exc:
                return WorkerResult(False, str(exc), "error")
            self.usage.record_completion(self.name, completion, route)
            action = parse_action(completion.text)
            messages.append(Message("assistant", completion.text))
            if isinstance(action, Final):
                return WorkerResult(True, action.text, "final")
            if isinstance(action, ParseProblem):
                messages.append(Message("user", action.text))
                continue
            raw = tools.execute(action.name, action.args)
            shown = _present(action.name, raw)
            if shown.before_chars != shown.after_chars:
                self.usage.record_compression(self.name, shown)
            messages.append(Message("tool", shown.text, name=action.name))
        return WorkerResult(False, "stopped: max steps without FINAL", "max_steps")

    def _pick(self, task: str):
        if (
            route_task(task) == "cheap"
            and self.cheap_provider is not None
            and self.cheap_model
        ):
            return self.cheap_provider, self.cheap_model, "cheap"
        return self.provider, self.model, "primary"


def _present(tool_name: str, raw: str) -> Compressed:
    # Skill text is the instruction. Don't cut it unless it is huge.
    if tool_name == "load_skill" and len(raw) <= 12000:
        return Compressed(raw, len(raw), len(raw))
    return compress_tool_output(raw)


class Toolbox:
    def __init__(
        self,
        workspace: Path,
        skills: SkillIndex,
        gate: ApprovalGate,
        usage: UsageLog,
        agent: str,
    ):
        self.workspace = workspace.resolve()
        self.skills = skills
        self.gate = gate
        self.usage = usage
        self.agent = agent

    def execute(self, name: str, args: dict) -> str:
        if not self.gate.allow(name, args):
            return f"BLOCKED: {name} needs an explicit human yes."
        handler = {
            "list_dir": self._list_dir,
            "read_file": self._read_file,
            "write_file": self._write_file,
            "run_terminal": self._run_terminal,
            "load_skill": self._load_skill,
            "send": self._send,
            "buy": self._buy,
            "delete": self._delete,
            "publish": self._publish,
        }.get(name)
        if handler is None:
            return f"ERROR: unknown tool {name}"
        try:
            return handler(args)
        except HarnessError as exc:
            return f"ERROR: {exc}"
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"ERROR: {exc}"

    def _list_dir(self, args: dict) -> str:
        path = _safe_path(self.workspace, str(args.get("path") or "."))
        if not path.is_dir():
            raise HarnessError("not a directory")
        names = sorted(item.name + ("/" if item.is_dir() else "") for item in path.iterdir())
        return "\n".join(names)

    def _read_file(self, args: dict) -> str:
        path = _safe_path(self.workspace, str(args.get("path") or ""))
        if not path.is_file():
            raise HarnessError(f"not a file: {args.get('path')}")
        return path.read_text(encoding="utf-8", errors="replace")

    def _write_file(self, args: dict) -> str:
        path = _safe_path(self.workspace, str(args.get("path") or ""))
        if path == self.workspace or path.is_dir():
            raise HarnessError("refusing to write over a directory")
        content = args.get("content")
        if not isinstance(content, str):
            raise HarnessError("content must be a string")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"wrote {path.relative_to(self.workspace)} ({len(content)} chars)"

    def _run_terminal(self, args: dict) -> str:
        command = str(args.get("command") or "")
        if not command.strip():
            raise HarnessError("command is empty")
        proc = subprocess.run(
            command,
            shell=True,
            cwd=self.workspace,
            timeout=20,
            capture_output=True,
            text=True,
        )
        chunks = [chunk for chunk in (proc.stdout, proc.stderr) if chunk]
        text = "\n".join(chunks)
        if proc.returncode != 0:
            text = f"{text}\nexit code {proc.returncode}".strip()
        return text or f"exit code {proc.returncode}"

    def _load_skill(self, args: dict) -> str:
        name = str(args.get("name") or "")
        skill = self.skills.get(name)
        if skill is None:
            known = ", ".join(self.skills.names()) or "(none)"
            raise HarnessError(f"unknown skill {name}. known: {known}")
        return skill.body

    def _send(self, args: dict) -> str:
        self.usage.record_noop(self.agent, "send")
        return f"approved; not sent to {args.get('to', '?')} (v0.1 does not send messages)"

    def _buy(self, args: dict) -> str:
        self.usage.record_noop(self.agent, "buy")
        return f"approved; not purchased ({args.get('item', '?')}). v0.1 does not spend money"

    def _publish(self, args: dict) -> str:
        self.usage.record_noop(self.agent, "publish")
        return f"approved; not published ({args.get('target', '?')}). v0.1 does not publish"

    def _delete(self, args: dict) -> str:
        path = _safe_path(self.workspace, str(args.get("path") or ""))
        if path == self.workspace:
            raise HarnessError("refusing to delete the workspace root")
        if path.is_dir():
            raise HarnessError("refusing to delete a directory; v0.1 deletes one file")
        if not path.exists():
            raise HarnessError("file does not exist")
        path.unlink()
        return f"deleted {path.relative_to(self.workspace)}"


def _safe_path(root: Path, raw: str) -> Path:
    if not raw:
        raise HarnessError("path is empty")
    candidate = Path(raw)
    path = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    if path != root and root not in path.parents:
        raise HarnessError("path escapes the workspace")
    return path
