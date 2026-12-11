"""Keep credentials out of prompts, diagnostics, and model-controlled processes."""

import os
import re
from dataclasses import replace
from pathlib import Path

from lst_kit.compress import strip_ansi
from lst_kit.types import Completion, Message


_HIDDEN = "[redacted]"
_FIELD = r"(?:[\w.-]+[_-])?(?:api[_-]?key|(?:api|access|refresh|auth|session)[_-]?token|token|client[_-]?secret|secret(?:[_-]?access)?[_-]?key|access[_-]?key(?:[_-]?id)?|private[_-]?key|password|secret)"
_SECRET_NAME = re.compile(_FIELD, re.I)
_ASSIGNMENT = re.compile(
    rf"""(?i)(?<![\w-])({_FIELD}["']?[ \t]*[:=][ \t]*)("(?:\\.|[^"\\\r\n])+"|'[^'\r\n]+')"""
)
_PROMPT_ASSIGNMENT = re.compile(rf"""(?i)(?<![\w-])({_FIELD}[ \t]*[:=][ \t]*)[^\s,'";\[\]]+""")
_PROMPT_DISCLOSURE = re.compile(
    r"(?i)(\b(?:password|passphrase|api[ _-]?key|access[ _-]?token|auth[ _-]?token|client[ _-]?secret)"
    r"(?:[ \t]+is[ \t]+|[ \t]*[:=][ \t]*))"
    r"""("(?:\\.|[^"\\\r\n])+"|'[^'\r\n]+'|[^\s,'";\[\]]+)"""
)
_ENV_ASSIGNMENT = re.compile(r"""(?m)(^[ \t]*(?:export[ \t]+)?([A-Z][A-Z0-9_]*)[ \t]*=[ \t]*)([^\s#'"\[\]]+)""")
_API_HEADER = re.compile(r"""(?i)(\b(?:api-key|x-api-key|x-goog-api-key)[ \t]*:[ \t]+)[^\s,'";\[\]]+""")
_TOKEN = re.compile(
    r"(?<![\w])(?:sk-[\w-]{12,}|gsk_[\w-]{16,}|xai-[\w-]{16,}|AIza[\w-]{32,}|"
    r"(?:gh[pousr]_|github_pat_)[\w-]{16,}|xox[baprs]-[\w-]{12,}|(?:AKIA|ASIA)[A-Z0-9]{16})"
)
_BEARER = re.compile(r"(?i)(\bBearer[ \t]+)[A-Za-z0-9._~+/=-]{8,}")
_AUTH_HEADER = re.compile(r"(?i)(\bAuthorization[ \t]*:[ \t]*(?:Basic|Bearer)[ \t]+)[A-Za-z0-9._~+/=-]+")
_URL_LOGIN = re.compile(r"(?i)(\b[a-z][a-z0-9+.-]*://)[^\s/@:]*:[^\s/@]+@")
_PRIVATE_KEY = re.compile(r"-----BEGIN [^\r\n-]*PRIVATE KEY-----.*?-----END [^\r\n-]*PRIVATE KEY-----", re.S)
_RUNTIME_ENV = {
    "APPDATA", "COMSPEC", "HOME", "HOMEDRIVE", "HOMEPATH", "LANG", "LC_ALL", "LC_CTYPE",
    "LOCALAPPDATA", "PATH", "PATHEXT", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)",
    "PROGRAMW6432", "PYTHONIOENCODING", "PYTHONPATH", "SYSTEMDRIVE", "SYSTEMROOT", "TEMP",
    "TERM", "TMP", "TMPDIR", "USERPROFILE", "VIRTUAL_ENV", "WINDIR",
}
_PRIVATE_DIRS = {".aws", ".codex", ".docker", ".git", ".gnupg", ".kube", ".lst-kit", ".ssh"}
_PRIVATE_FILES = {
    ".envrc", ".git-credentials", ".netrc", "_netrc", ".npmrc", ".pypirc", "auth.json",
    "credentials.json", "id_dsa", "id_ecdsa", "id_ed25519", "id_rsa", "secrets.json",
}


class CredentialFilter:
    def __init__(self, *, names=(), values=()):
        extra = {name.upper() for name in names if name}
        secrets = set(values)
        secrets.update(
            value for name, value in os.environ.items()
            if name.upper() in extra or _SECRET_NAME.fullmatch(name)
        )
        self._values = tuple(sorted({value.strip() for value in secrets if value and value.strip()}, key=len, reverse=True))

    def text(self, text: str) -> str:
        plain = strip_ansi(text)
        safe = plain
        for value in self._values:
            safe = safe.replace(value, _HIDDEN)
        safe = _PRIVATE_KEY.sub(_HIDDEN, safe)
        safe = _URL_LOGIN.sub(r"\1[redacted]@", safe)
        safe = _AUTH_HEADER.sub(r"\1[redacted]", safe)
        safe = _BEARER.sub(r"\1[redacted]", safe)
        safe = _API_HEADER.sub(r"\1[redacted]", safe)
        safe = _TOKEN.sub(_HIDDEN, safe)
        safe = _ASSIGNMENT.sub(_hide_assignment, safe)
        safe = _ENV_ASSIGNMENT.sub(_hide_env_assignment, safe)
        return text if safe == plain else safe

    def prompt(self, text: str) -> str:
        """Also hide inline, unquoted assignments in user input, without rewriting ordinary tool code."""
        safe = _PROMPT_ASSIGNMENT.sub(r"\1[redacted]", self.text(strip_ansi(text)))
        return _PROMPT_DISCLOSURE.sub(r"\1[redacted]", safe)

    def data(self, value):
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            filtered = {}
            for key, item in value.items():
                name = str(key)
                secret_field = _SECRET_NAME.fullmatch(name) or name.lower() == "authorization"
                filtered[self.text(name)] = _HIDDEN if secret_field and isinstance(item, str) and item else self.data(item)
            return filtered
        if isinstance(value, list):
            return [self.data(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.data(item) for item in value)
        return value

    def message(self, message: Message) -> Message:
        return replace(
            message, content=self.text(message.content), name=self.text(message.name),
            tool_call_id=self.text(message.tool_call_id), tool_calls=self.data(message.tool_calls),
            response_items=self.data(message.response_items),
        )

    def completion(self, result: Completion) -> Completion:
        return replace(
            result, text=self.text(result.text), provider=self.text(result.provider), model=self.text(result.model),
            tool_calls=self.data(result.tool_calls), response_items=self.data(result.response_items),
        )

    def emit(self, chunks, callback) -> None:
        """Check joined output before releasing any split credential to the caller."""
        combined = "".join(chunks)
        safe = self.text(combined)
        if safe != combined:
            callback(safe)
        else:
            for chunk in chunks:
                callback(chunk)

    def environment(self, *, codex: bool = False) -> dict[str, str]:
        allowed = _RUNTIME_ENV | {"CODEX_HOME"} if codex else _RUNTIME_ENV
        return {
            name: value for name, value in os.environ.items()
            if name.upper() in allowed and self.text(value) == value
        }


def is_credential_path(path: Path) -> bool:
    parts = tuple(part.casefold() for part in path.parts)
    name = path.name.casefold()
    env_file = (name == ".env" or name.startswith(".env.")) and not name.endswith((".example", ".sample", ".template"))
    return (
        env_file or name in _PRIVATE_FILES or bool(_PRIVATE_DIRS.intersection(parts))
        or name.endswith((".key", ".p12", ".pfx"))
        or any(parts[index:index + 2] == ("gh", "hosts.yml") for index in range(len(parts)))
    )


def _hide_assignment(match: re.Match) -> str:
    value = match[2]
    quote = value[0]
    return f"{match[1]}{quote}{_HIDDEN}{quote}"


def _hide_env_assignment(match: re.Match) -> str:
    return f"{match[1]}{_HIDDEN}" if _SECRET_NAME.fullmatch(match[2]) else match[0]
