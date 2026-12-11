"""Command-line entry point for lst-kit."""

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from lst_kit import __version__
from lst_kit.agent import Worker
from lst_kit.approval import ApprovalGate
from lst_kit.config import INIT_TOML, build_provider, load_config, select_provider
from lst_kit.credentials import CredentialFilter
from lst_kit.doctor import checks as doctor_checks
from lst_kit.memory import WORKTREE, init_memory, workspace_memory
from lst_kit.meter import Meter, load_prices, meter_from_events
from lst_kit.provider import MockProvider, probe_base
from lst_kit.skills import load_skills
from lst_kit.team import run_team
from lst_kit.types import HarnessError
from lst_kit.usage import UsageLog
from lst_kit.workflows import MODES, debt, review_task


def main(argv: list[str] | None = None) -> int:
    if argv is None and sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
        # Redirected Windows output may use a legacy encoding that cannot represent a path or reply.
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(
        prog="lst-kit",
        description="lst-kit: an open-source AI harness for any model, including local LLMs.",
        epilog="Use 'lst-kit ultra review' or 'lst-kit audit --mode ultra' for a deeper pass.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    init = sub.add_parser("init", help="set up config, skills and workspace memory if missing")
    init.add_argument("--dir", default=".", help="directory to set up")

    run = sub.add_parser("run", help="one worker, one task")
    run.add_argument("task")
    run.add_argument("--lean", action="store_true", help="use a compact prompt and favor reuse")
    audio = sub.add_parser("audio", help="open the game-audio playbook or run an audio task")
    audio.add_argument("task", nargs="?", help="game-audio task for the worker")
    review = sub.add_parser("review", aliases=["ultra-review"], help="review a Git diff and affected code")
    review.add_argument("target", nargs="?", default="uncommitted", help="uncommitted, staged, branch, or GitHub PR URL")
    review.add_argument("--base", help="base ref for a branch review (default is the upstream ref)")
    audit = sub.add_parser("audit", help="review the whole repository in priority order")
    for command in (review, audit):
        command.add_argument("--mode", choices=MODES, help="review intensity (default: full)")
        command.add_argument("--focus", default="", help="what to pay particular attention to")
    for command in (run, audio, review, audit):
        command.add_argument("--config")
        command.add_argument("--provider", help="use a configured provider for this run")
        command.add_argument("--workspace", default=".")
        command.add_argument("--mock", action="store_true", help="answer without a model or a key")
        command.add_argument("--text-tools", action="store_true", help="use TOOL/FINAL text for tool calls")

    skills = sub.add_parser("skills", help="list skill names and descriptions")
    skills.add_argument("--config")

    check = sub.add_parser("check", help="show providers and whether keys are set")
    check.add_argument("--config")

    doctor = sub.add_parser("doctor", help="check provider keys, models, and Ollama live")
    doctor.add_argument("--config")
    doctor.add_argument("--provider", help="check just this configured provider")

    workflow = sub.add_parser("workflow", help="run a king agent with named workers")
    workflow.add_argument("goal", nargs="?")
    workflow.add_argument("--worker", action="append", metavar="NAME[=PROVIDER/MODEL]")
    workflow.add_argument("--config")
    workflow.add_argument("--provider", help="use a configured provider for the king and unpinned workers")
    workflow.add_argument("--workspace", default=".")
    workflow.add_argument("--max-rounds", type=int, default=8)
    workflow.add_argument("--max-exchanges", type=int, default=2)
    workflow.add_argument("--jobs", type=int, default=4, help="maximum concurrent workers in a read-only batch (default: 4)")
    workflow.add_argument("--allow-writes", action="store_true", help="give workers the regular tool set")
    workflow.add_argument("--always-allow", action="store_true", help="automatically approve lst-kit tool hooks for this workflow")
    workflow.add_argument("--verify", action="store_true", help="require the configured checks to pass")
    workflow.add_argument("--resume", metavar="RUN_ID", help="rerun verification for a saved run without calling the models")
    workflow.add_argument("--trace", action="store_true", help="print the delegation transcript")
    workflow.add_argument("--full-context", action="store_true", help="use the standard prompt and uncompressed worker relays")
    workflow.add_argument("--text-tools", action="store_true", help="use TOOL/FINAL text for tool calls")
    workflow.add_argument("--mock", action="store_true", help="demonstrate handoffs without a model or key")
    for command in (run, audio, review, audit, workflow):
        command.add_argument("--private", action="store_true", help="skip reading and saving workspace memory")

    debt_cmd = sub.add_parser("debt", help="list deferred shortcuts with file and line numbers")
    debt_cmd.add_argument("marker", nargs="?", default="shortcut:")
    debt_cmd.add_argument("--workspace", default=".")

    usage = sub.add_parser("usage", aliases=["gain", "band"], help="show measured token and spend totals")
    usage.add_argument("--path", default=".lst-kit/usage.jsonl")
    usage.add_argument("--prices")

    help_cmd = sub.add_parser("help", help="show general or command-specific help")
    help_cmd.add_argument("command", nargs="?", choices=tuple(sub.choices))

    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) >= 2 and argv[0] in MODES and argv[1] in {"review", "audit"}:
        argv = [argv[1], "--mode", argv[0], *argv[2:]]
    args = parser.parse_args(argv)
    try:
        directory = getattr(args, "workspace", None) or getattr(args, "dir", None)
        if directory and Path(directory).exists() and not Path(directory).is_dir():
            raise HarnessError("Choose a project directory for --workspace or --dir.")
        if args.cmd == "init":
            return _init(args)
        if args.cmd == "help":
            (sub.choices[args.command] if args.command else parser).print_help()
            return 0
        if args.cmd in {"run", "audio", "review", "ultra-review", "audit"}:
            return _run(args)
        if args.cmd == "debt":
            print(debt(Path(args.workspace).resolve(), args.marker) or "No matching debt markers.")
            return 0
        if args.cmd == "skills":
            return _skills(args)
        if args.cmd in {"usage", "gain", "band"}:
            return _usage(args)
        if args.cmd == "doctor":
            return _doctor(args)
        if args.cmd == "workflow":
            return run_team(args)
        return _check(args)
    except HarnessError as exc:
        print(CredentialFilter().text(f"error: {exc}"))
        return 1
    except OSError as exc:
        print(CredentialFilter().text(f"error: {exc}. Check the path and file permissions."))
        return 1


def _delta(text: str) -> None:
    sys.stderr.write(text)
    sys.stderr.flush()


def _init(args) -> int:
    root = Path(args.dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "lst-kit.toml"
    if config_path.exists():
        print(f"kept {config_path.name}")
    else:
        config_path.write_text(INIT_TOML, encoding="utf-8")
        print(f"wrote {config_path.name}")
    skills = root / "skills"
    if not skills.exists():
        skills.mkdir()
        print("created skills/")
    init_memory(root)
    print(f"workspace memory: {WORKTREE.as_posix()} (use --private to skip)")
    config = load_config(config_path)
    ollama = config.providers.get("ollama")
    if ollama is not None and ollama.base_url:
        print("Ollama (optional for offline tests):", probe_base(ollama.base_url))
    print("next:")
    print("  lst-kit check")
    print("  lst-kit skills")
    print('  lst-kit run "Summarize this workspace" --mock')
    return 0


def _run(args) -> int:
    workspace = Path(args.workspace).resolve()
    config = select_provider(load_config(Path(args.config) if args.config else None), args.provider)
    credentials = config.credential_filter()
    read_only = args.cmd in {"review", "ultra-review", "audit"}
    if read_only:
        mode = args.mode or ("ultra" if args.cmd == "ultra-review" else "full")
        prompt = credentials.prompt(args.focus)
        task = review_task(workspace, args.cmd, getattr(args, "target", ""), mode, getattr(args, "base", None), prompt)
        if task is None:
            print("No files to audit." if args.cmd == "audit" else "No changes to review.")
            return 0
    else:
        task = prompt = credentials.prompt(args.task or "")
    skills = load_skills(_search_paths(config))
    skill = None
    if args.cmd == "audio":
        skill = skills.get("game-audio")
        if skill is None:
            raise HarnessError("game-audio skill is missing")
        if args.task is None:
            print(credentials.text(skill.body), end="")
            return 0
    usage = UsageLog(workspace / ".lst-kit" / "usage.jsonl", credentials=credentials)
    prices = load_prices()
    meter = Meter(prices)
    if args.mock:
        provider = MockProvider(["FINAL\nmock ok"])
        model = "mock"
        cheap_provider = None
        cheap_model = None
        max_steps = 4
    else:
        provider = build_provider(config.providers[config.provider], timeout=config.timeout)
        model = config.model
        cheap_provider = None
        cheap_model = None
        if config.cheap_provider:
            cheap_spec = config.providers[config.cheap_provider]
            if config.cheap_provider == config.provider and cheap_spec.kind == "codex":
                cheap_provider = provider
            else:
                cheap_provider = build_provider(cheap_spec, timeout=config.timeout)
            cheap_model = config.cheap_model
        max_steps = config.max_steps
    worker = Worker(
        name="main",
        provider=provider,
        model=model,
        workspace=workspace,
        skills=skills,
        gate=ApprovalGate(credentials=credentials),
        usage=usage,
        cheap_provider=cheap_provider,
        cheap_model=cheap_model,
        max_steps=max_steps,
        context_budget=config.context_budget,
        stream=not args.mock,
        on_delta=None if args.mock else _delta,
        native_tools=not args.text_tools,
        meter=meter,
        budget_usd=config.budget_usd,
        job=usage.run_id,
        read_only=read_only,
        lean=getattr(args, "lean", False),
        credentials=credentials,
        memory=workspace_memory(workspace, prompt, credentials, private=args.private, budget=config.context_budget),
    )
    result = worker.run(task, skill=skill)
    if not result.ok and result.kind == "error":
        print(f"error: {result.text}")
    else:
        print(result.text)
    print(usage.render())
    return 0 if result.ok else 1


def _usage(args) -> int:
    path = Path(args.path)
    if not path.is_file():
        print("no usage")
        return 0
    events = []
    try:
        with path.open(encoding="utf-8-sig") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    raise HarnessError(f"Invalid usage record in {path} at line {number}. Check the JSON.") from None
                if not isinstance(event, dict):
                    raise HarnessError(f"Expected a usage record in {path} at line {number}.")
                events.append(event)
    except UnicodeError:
        raise HarnessError(f"Cannot read {path} as UTF-8. Use --path to select a usage log.") from None
    prices = load_prices(Path(args.prices) if args.prices else None)
    try:
        meter = meter_from_events(events, prices)
    except (TypeError, ValueError, OverflowError):
        raise HarnessError(f"Invalid token totals in {path}. Check the usage log.") from None
    print(CredentialFilter().text(meter.render()))
    return 0


def _skills(args) -> int:
    config = _maybe_config(args.config)
    index = load_skills(_search_paths(config))
    if not index.skills:
        print("(no skills)")
        return 0
    credentials = config.credential_filter() if config is not None else CredentialFilter()
    print(credentials.text(index.catalog()))
    return 0


def _check(args) -> int:
    config = load_config(Path(args.config) if args.config else None)
    credentials = config.credential_filter()
    print(credentials.text(f"provider {config.provider} model {config.model}"))
    print(credentials.text(f"cheap {config.cheap_provider} model {config.cheap_model}"))
    for spec in config.providers.values():
        if spec.kind == "codex":
            key = "Codex CLI sign-in"
        elif spec.key_env:
            state = "set" if os.environ.get(spec.key_env, "").strip() else "missing"
            key = f"key {spec.key_env} {state}"
        else:
            key = "no key"
        where = spec.base_url or spec.kind
        print(credentials.text(f"  {spec.name}: {spec.kind} {where} model {spec.model} ({key})"))
    skills = load_skills(_search_paths(config))
    print(credentials.text(f"skills: {', '.join(skills.names()) or '(none)'}"))
    return 0


def _doctor(args) -> int:
    try:
        config = load_config(Path(args.config) if args.config else None)
        if args.provider is not None:
            config = select_provider(config, args.provider)
            config = replace(config, providers={config.provider: config.providers[config.provider]})
    except (HarnessError, OSError, ValueError) as exc:
        print(CredentialFilter().text(f"FAIL config - {exc}. Fix lst-kit.toml or point --config at a valid file."))
        return 1
    except (AttributeError, TypeError):
        print("FAIL config - Unexpected value type. Check the run, providers, and skills tables in lst-kit.toml.")
        return 1
    failed = False
    credentials = config.credential_filter()
    for check in doctor_checks(config):
        print(credentials.text(f"{'PASS' if check.ok else 'FAIL'} {check.label} - {check.detail}"), flush=True)
        failed |= not check.ok
    return int(failed)


def _maybe_config(path: str | None):
    if path:
        return load_config(Path(path))
    found = Path.cwd() / "lst-kit.toml"
    if found.is_file():
        return load_config(found)
    return None


def _search_paths(config) -> list[Path]:
    extra = list(config.skill_paths) if config is not None else []
    return extra + [Path.cwd() / "skills", Path.home() / ".lst-kit" / "skills"]
