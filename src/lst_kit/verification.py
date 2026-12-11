"""Run configured checks on a copy of the workflow's verification inputs."""

import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath

from lst_kit.credentials import CredentialFilter, is_credential_path
from lst_kit.types import HarnessError


_IGNORED = {".git", ".lst-kit", ".venv", "__pycache__", ".pytest_cache"}
_OUTPUT_LIMIT = 4_000


@dataclass(frozen=True)
class Check:
    name: str
    argv: tuple[str, ...]
    timeout: float = 60


@dataclass(frozen=True)
class VerificationSpec:
    inputs: tuple[str, ...]
    checks: tuple[Check, ...]
    python_paths: tuple[str, ...] = ()
    docker_image: str | None = None


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str
    exit_code: int | None
    output: str


@dataclass(frozen=True)
class VerificationReport:
    revision: str | None
    checks: tuple[CheckResult, ...]
    problem: str = ""

    @property
    def status(self) -> str:
        if self.problem or not self.checks or any(check.status == "blocked" for check in self.checks):
            return "blocked"
        return "failed" if any(check.status == "failed" for check in self.checks) else "verified"

    def render(self, *, include_pass_output: bool = False) -> str:
        revision = f" (inputs {self.revision[:12]})" if self.revision else ""
        verdict = "passed" if self.status == "verified" else self.status
        lines = [f"Verification {verdict}{revision}"]
        if self.problem:
            lines.append(self.problem)
        for check in self.checks:
            code = f" (exit {check.exit_code})" if check.exit_code is not None else ""
            lines.append(f"{check.name} {check.status}{code}")
            if check.output and (check.status != "passed" or include_pass_output):
                lines.append(check.output)
        return "\n".join(lines)


@dataclass(frozen=True)
class Checkpoint:
    goal: str
    revision: str | None


def load_verification(raw: object) -> VerificationSpec | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise HarnessError("verification must be a TOML table")
    inputs = _paths(raw.get("inputs"), "inputs")
    rows = raw.get("checks")
    if not inputs or not isinstance(rows, list) or not rows:
        raise HarnessError("verification needs input paths and at least one check")
    checks = []
    names = set()
    for row in rows:
        if not isinstance(row, dict):
            raise HarnessError("each verification check must be a table")
        name, argv = row.get("name"), row.get("argv")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in names:
            raise HarnessError("verification checks need distinct names using letters, numbers, dots, dashes, or underscores")
        if (
            not isinstance(argv, list) or not argv
            or any(not isinstance(arg, str) or "\0" in arg for arg in argv)
            or not argv[0].strip()
        ):
            raise HarnessError(f"verification check {name} needs an argv array beginning with an executable")
        timeout = row.get("timeout", 60)
        if isinstance(timeout, bool) or not isinstance(timeout, (float, int)) or not math.isfinite(timeout) or timeout <= 0:
            raise HarnessError(f"verification check {name} timeout must be a positive number of seconds")
        checks.append(Check(name, tuple(argv), timeout))
        names.add(name)
    image = raw.get("docker_image")
    if image is not None and (not isinstance(image, str) or not re.fullmatch(r"[A-Za-z0-9][\w./:@-]*", image)):
        raise HarnessError("verification.docker_image must name a local Docker image")
    return VerificationSpec(inputs, tuple(checks), _paths(raw.get("python_paths", []), "python_paths"), image)


def _paths(values: object, key: str) -> tuple[str, ...]:
    if not isinstance(values, list):
        raise HarnessError(f"verification.{key} must be an array of workspace-relative paths")
    paths = []
    for value in values:
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            raise HarnessError(f"verification.{key} must contain nonempty paths")
        path = Path(value)
        windows = PureWindowsPath(value)
        if path.anchor or windows.anchor or ".." in windows.parts or any(part.casefold() in _IGNORED for part in path.parts):
            raise HarnessError(f"verification.{key} has an invalid workspace path: {value}")
        if is_credential_path(path):
            raise HarnessError(f"verification.{key} contains a credential file or directory")
        paths.append(path.as_posix())
    return tuple(paths)


class Verifier:
    def __init__(
        self, workspace: Path, spec: VerificationSpec, run_id: str, goal: str, *,
        resumed_from: str | None = None, credentials: CredentialFilter | None = None,
    ):
        self.workspace = workspace.resolve()
        self.spec = spec
        self.run_id = run_id
        self.credentials = credentials or CredentialFilter()
        self.goal = self.credentials.text(goal)
        self.resumed_from = resumed_from
        self.attempts: list[VerificationReport] = []
        self.repair_attempted = False
        self.path = _checkpoint_path(self.workspace, run_id)

    def check(self) -> VerificationReport:
        self._save("checking")
        revision = None
        checks: tuple[CheckResult, ...] = ()
        try:
            with tempfile.TemporaryDirectory(prefix="lst-kit-check-") as directory:
                scratch = Path(directory)
                snapshot = scratch / "workspace"
                snapshot.mkdir()
                revision = _snapshot(self.workspace, self.spec.inputs, snapshot)
                checks = _run_checks(self.spec, snapshot, scratch, self.credentials)
                current = _snapshot(self.workspace, self.spec.inputs)
            problem = "" if revision == current else "Verification inputs changed while the checks ran. Run verification again."
        except (OSError, HarnessError) as exc:
            problem = f"Could not verify the workspace: {exc}"
        report = VerificationReport(revision, checks, self.credentials.text(problem))
        self.attempts.append(report)
        self._save(report.status)
        return report

    def start_repair(self) -> None:
        self.repair_attempted = True
        self._save("repairing")

    def _save(self, status: str) -> None:
        path = _checkpoint_path(self.workspace, self.run_id)
        data = {
            "version": 1,
            "run_id": self.run_id,
            "goal": self.goal,
            "resumed_from": self.resumed_from,
            "status": status,
            "settings": asdict(self.spec),
            "repair_attempted": self.repair_attempted,
            "attempts": [dict(asdict(report), status=report.status) for report in self.attempts],
        }
        temporary = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, prefix=f".{self.run_id}-", delete=False,
            ) as handle:
                temporary = Path(handle.name)
                json.dump(self.credentials.data(data), handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            temporary.replace(path)
        except OSError as exc:
            raise HarnessError(f"could not save verification checkpoint: {exc}") from None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def load_checkpoint(workspace: Path, run_id: str) -> Checkpoint:
    path = _checkpoint_path(workspace.resolve(), run_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HarnessError(f"could not read verification checkpoint {run_id}: {exc}") from None
    if (
        not isinstance(data, dict) or data.get("version") != 1 or data.get("run_id") != run_id
        or not isinstance(data.get("goal"), str)
    ):
        raise HarnessError(f"invalid verification checkpoint {run_id}")
    attempts = data.get("attempts")
    latest = attempts[-1] if isinstance(attempts, list) and attempts else None
    revision = latest.get("revision") if isinstance(latest, dict) else None
    return Checkpoint(data["goal"], revision if isinstance(revision, str) else None)


def _checkpoint_path(workspace: Path, run_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{12}", run_id):
        raise HarnessError("verification run id must be the 12-character id printed by lst-kit")
    path = workspace / ".lst-kit" / "runs" / f"{run_id}.json"
    if not path.resolve().is_relative_to(workspace):
        raise HarnessError("verification checkpoint path escapes the workspace")
    return path


def _snapshot(workspace: Path, inputs: tuple[str, ...], destination: Path | None = None) -> str:
    digest = hashlib.sha256()
    seen: set[Path] = set()

    def visit(relative: Path) -> None:
        if relative.anchor or ".." in relative.parts:
            raise HarnessError(f"verification input escapes the workspace: {relative}")
        if relative in seen or is_credential_path(relative) or any(part.casefold() in _IGNORED for part in relative.parts):
            return
        seen.add(relative)
        source = workspace / relative
        digest.update(relative.as_posix().encode("utf-8", "surrogatepass") + b"\0")
        if source.resolve() != source:
            raise HarnessError(f"verification input goes through a link: {relative}")
        try:
            info = source.lstat()
        except FileNotFoundError:
            digest.update(b"missing\0")
            return
        reparse = getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        if stat.S_ISLNK(info.st_mode) or reparse:
            raise HarnessError(f"verification input is a link: {relative}")
        target = destination / relative if destination is not None else None
        if stat.S_ISDIR(info.st_mode):
            digest.update(b"directory\0")
            if target is not None:
                target.mkdir(parents=True, exist_ok=True)
            for child in sorted(source.iterdir()):
                visit(relative / child.name)
        elif stat.S_ISREG(info.st_mode):
            digest.update(f"file:{stat.S_IMODE(info.st_mode)}\0".encode("ascii"))
            if target is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target, follow_symlinks=False)
            with (target or source).open("rb") as handle:
                digest.update(hashlib.file_digest(handle, "sha256").digest())
        else:
            raise HarnessError(f"verification input is not a regular file or directory: {relative}")

    for value in sorted(inputs):
        visit(Path(value))
    return digest.hexdigest()


def _run_checks(
    spec: VerificationSpec, snapshot: Path, scratch: Path, credentials: CredentialFilter,
) -> tuple[CheckResult, ...]:
    if len(spec.checks) == 1:
        return (_run_check(spec.checks[0], spec, snapshot, scratch, credentials),)
    results = []
    for index, check in enumerate(spec.checks):
        check_home = scratch / f"check-{index}"
        check_workspace = check_home / "workspace"
        shutil.copytree(snapshot, check_workspace)
        results.append(_run_check(check, spec, check_workspace, check_home, credentials))
    return tuple(results)


def _run_check(
    check: Check, spec: VerificationSpec, snapshot: Path, scratch: Path, credentials: CredentialFilter,
) -> CheckResult:
    name = credentials.text(check.name)
    if credentials.data(check.argv) != check.argv:
        return CheckResult(name, "blocked", None, "Check arguments contain credentials.")
    executable, *arguments = check.argv
    environment = _environment(scratch, credentials)
    container = None
    if spec.docker_image:
        docker = shutil.which("docker")
        if docker is None:
            return CheckResult(name, "blocked", None, "Docker is required for the configured verification image.")
        container = "lst-kit-check-" + uuid.uuid4().hex
        executable = "python" if executable == "{python}" else executable
        argv = _docker_command(docker, container, spec, snapshot, executable, arguments)
    else:
        executable = sys.executable if executable == "{python}" else executable
        argv = [executable, *arguments]
        if spec.python_paths:
            environment["PYTHONPATH"] = os.pathsep.join(str(snapshot / path) for path in spec.python_paths)
    with tempfile.TemporaryFile(dir=scratch) as output:
        try:
            result = subprocess.run(
                argv, cwd=snapshot, env=environment, stdin=subprocess.DEVNULL, stdout=output,
                stderr=subprocess.STDOUT, timeout=check.timeout, check=False,
            )
        except subprocess.TimeoutExpired:
            if container:
                _remove_container(argv[0], container, environment)
            detail = _excerpt(output, credentials)
            return CheckResult(name, "blocked", None, f"Timed out after {check.timeout:g}s.\n{detail}".rstrip())
        except KeyboardInterrupt:
            if container:
                _remove_container(argv[0], container, environment)
            raise
        except OSError as exc:
            return CheckResult(name, "blocked", None, credentials.text(f"Could not start the check: {exc}"))
        exit_code = result.returncode
        if exit_code == 0:
            status = "passed"
        elif container and exit_code in {125, 126, 127}:
            status = "blocked"
        else:
            status = "failed"
        return CheckResult(name, status, exit_code, _excerpt(output, credentials))


def _environment(scratch: Path, credentials: CredentialFilter) -> dict[str, str]:
    env = {
        key: value for key, value in credentials.environment().items()
        if key.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "PATHEXT", "COMSPEC"}
    }
    env.update(dict.fromkeys(("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TMP", "TEMP", "TMPDIR"), str(scratch)))
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    return env


def _docker_command(
    docker: str, container: str, spec: VerificationSpec, snapshot: Path, executable: str, arguments: list[str],
) -> list[str]:
    mount = io.StringIO()
    csv.writer(mount, lineterminator="\n").writerow(("type=bind", f"source={snapshot}", "target=/workspace"))
    argv = [
        docker, "--context", "default", "run", "--rm", "--pull=never", "--name", container, "--network=none",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=128",
        "--mount", mount.getvalue().removesuffix("\n"), "--workdir=/workspace",
        "--env=HOME=/tmp", "--env=PYTHONDONTWRITEBYTECODE=1", "--env=PYTHONNOUSERSITE=1",
    ]
    if os.name != "nt":
        argv += ["--user", f"{os.getuid()}:{os.getgid()}"]
    if spec.python_paths:
        argv += ["--env", "PYTHONPATH=" + ":".join(f"/workspace/{path}" for path in spec.python_paths)]
    return [*argv, f"--entrypoint={executable}", str(spec.docker_image), *arguments]


def _remove_container(docker: str, name: str, environment: dict[str, str]) -> None:
    try:
        subprocess.run(
            [docker, "--context", "default", "rm", "--force", name], env=environment,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass


def _excerpt(output, credentials: CredentialFilter) -> str:
    size = output.seek(0, os.SEEK_END)
    output.seek(0)
    if size <= _OUTPUT_LIMIT:
        return credentials.text(output.read().decode("utf-8", errors="replace")).strip()
    head = output.read(_OUTPUT_LIMIT // 2).rpartition(b"\n")[0]
    output.seek(-_OUTPUT_LIMIT // 2, os.SEEK_END)
    tail = output.read().partition(b"\n")[2]
    excerpt = (head + b"\n[check output clipped]\n" + tail).decode("utf-8", errors="replace")
    return credentials.text(excerpt).strip()
