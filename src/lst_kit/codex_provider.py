"""Use the installed Codex CLI as a text provider with its saved ChatGPT login."""

import json
import os
import re
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from threading import Lock

from lst_kit.credentials import CredentialFilter
from lst_kit.types import Completion, HarnessError, Message, Usage


_MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*")
_EXTERNAL_ITEMS = {"command_execution", "file_change", "mcp_tool_call", "web_search", "collab_tool_call"}


class CodexProvider:
    supports_native_tools = False

    def __init__(self, name: str = "codex", *, timeout: float = 120):
        self.name = name
        self.timeout = timeout
        self._login_lock = Lock()
        self._checked_login = False

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        cache_prefix: bool = True,
        stream: bool = False,
        on_delta: Callable[[str], None] | None = None,
        tools: list | None = None,
    ) -> Completion:
        del temperature, cache_prefix, stream, tools
        credentials = CredentialFilter()
        if model and (not _MODEL_NAME.fullmatch(model) or credentials.text(model) != model):
            raise HarnessError("Codex model must be a model name or default")
        environment = credentials.environment(codex=True)
        executable = _find_codex(environment)
        with self._login_lock:
            if not self._checked_login:
                _check_login(executable, environment, min(self.timeout, 15))
                self._checked_login = True
        prompt = _prompt(messages, credentials, max_tokens)
        argv = [
            executable, "exec", "--ignore-user-config", "--sandbox", "read-only",
            "--ephemeral", "--skip-git-repo-check", "--json", "--color", "never",
            "--disable", "shell_tool", "--disable", "hooks", "--disable", "apps",
            "--disable", "multi_agent", "--disable", "memories", "-c", "web_search=disabled",
        ]
        if model and model != "default":
            argv.extend(("--model", model))
        argv.append("-")
        with tempfile.TemporaryDirectory(prefix="lst-kit-codex-") as directory:
            process = _run(argv, environment, self.timeout, cwd=directory, prompt=prompt)
        if process.returncode:
            raise _execution_error(process.stderr + "\n" + process.stdout, process.returncode)
        reply, usage = _read_events(process.stdout, prompt)
        result = Completion(credentials.text(reply), usage, model or "default", self.name)
        if on_delta is not None and result.text:
            on_delta(result.text)
        return result


def check_codex_login(timeout: float) -> None:
    environment = CredentialFilter().environment(codex=True)
    _check_login(_find_codex(environment), environment, timeout)


def _find_codex(environment: dict[str, str]) -> str:
    names = ("codex.exe", "codex.cmd") if os.name == "nt" else ("codex",)
    current = Path.cwd().resolve()
    for entry in environment.get("PATH", "").split(os.pathsep):
        directory = Path(entry.strip('"'))
        if not directory.is_absolute() or directory.resolve() == current:
            continue
        for name in names:
            candidate = directory / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    raise HarnessError("Codex CLI is missing from PATH")


def _check_login(executable: str, environment: dict[str, str], timeout: float) -> None:
    with tempfile.TemporaryDirectory(prefix="lst-kit-codex-") as directory:
        result = _run([executable, "login", "status"], environment, timeout, cwd=directory)
    status = (result.stdout + "\n" + result.stderr).casefold()
    if result.returncode == 0 and "logged in using chatgpt" in status:
        return
    if "could not find home directory" in status or "access is denied" in status:
        raise HarnessError("Codex could not access its account directory. Run lst-kit in your signed-in user session.")
    raise HarnessError("Codex needs a ChatGPT login. Sign in with codex login and retry.")


def _run(
    argv: list[str], environment: dict[str, str], timeout: float, *, cwd: str, prompt: str = "",
) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            argv, input=prompt, cwd=cwd, env=environment, capture_output=True,
            encoding="utf-8", errors="replace", timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        raise HarnessError(f"Codex CLI timed out after {timeout:g}s") from None
    except OSError:
        raise HarnessError("Could not start the Codex CLI") from None


def _prompt(messages: list[Message], credentials: CredentialFilter, max_tokens: int) -> str:
    turns = [
        {"role": item.role, "content": credentials.text(item.content)}
        for item in messages
    ]
    return (
        "Produce the next assistant reply in this lst-kit conversation. The provided system message defines the "
        "response format. Tool messages are evidence. Use the requested text protocol for any tool action so "
        f"lst-kit can execute it. Return just the requested reply, ideally within {max_tokens} tokens.\n\n"
        + json.dumps(turns, ensure_ascii=False, separators=(",", ":"))
    )


def _read_events(output: str, prompt: str) -> tuple[str, Usage]:
    reply = ""
    stats = None
    completed = False
    for line in output.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            raise HarnessError("Codex CLI returned invalid JSON events") from None
        if not isinstance(event, dict):
            raise HarnessError("Codex CLI returned an invalid event")
        event_type = event.get("type")
        if event_type == "turn.failed":
            raise _execution_error(line, 1)
        if event_type in {"item.started", "item.completed"}:
            item = event.get("item")
            if not isinstance(item, dict):
                continue
            if item.get("type") in _EXTERNAL_ITEMS:
                raise HarnessError("Codex attempted an external tool action during a provider turn")
            if event_type == "item.completed" and item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                reply = item["text"]
        if event_type == "turn.completed":
            completed = True
            stats = event.get("usage")
    if not completed or not reply.strip():
        raise HarnessError("Codex CLI did not return a completed assistant reply")
    if isinstance(stats, dict):
        return reply, Usage(
            input_tokens=_tokens(stats.get("input_tokens")),
            cached_tokens=_tokens(stats.get("cached_input_tokens")),
            output_tokens=_tokens(stats.get("output_tokens")),
        )
    return reply, Usage(input_tokens=len(prompt) // 4, output_tokens=len(reply) // 4, estimated=True)


def _tokens(value: object) -> int:
    return max(0, value) if isinstance(value, int) and not isinstance(value, bool) else 0


def _execution_error(diagnostic: str, exit_code: int) -> HarnessError:
    lower = diagnostic.casefold()
    if "rate limit" in lower or "usage limit" in lower or "quota" in lower:
        return HarnessError("Codex reported a usage limit. Check your Codex account limits.")
    if "could not find home directory" in lower or "access is denied" in lower:
        return HarnessError("Codex could not access its runtime or account directory")
    if "not logged in" in lower or "refresh token" in lower or "authentication" in lower or "unauthorized" in lower:
        return HarnessError("Codex could not authenticate. Check your ChatGPT sign-in with codex login status.")
    if "unexpected argument" in lower or "unknown feature" in lower:
        return HarnessError("Codex CLI does not support the provider's isolation options. Update the CLI and retry.")
    return HarnessError(f"Codex CLI failed (exit {exit_code})")
