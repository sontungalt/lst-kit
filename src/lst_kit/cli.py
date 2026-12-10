"""Command line. `lst-kit run`, `skills`, and `check`."""

import argparse
import json
import os
import sys
from pathlib import Path

from lst_kit.agent import Worker
from lst_kit.approval import ApprovalGate
from lst_kit.config import INIT_TOML, build_provider, load_config
from lst_kit.meter import Meter, load_prices, meter_from_events
from lst_kit.provider import MockProvider, probe_base
from lst_kit.skills import load_skills
from lst_kit.types import HarnessError
from lst_kit.usage import UsageLog


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lst-kit",
        description="lst-kit: an open-source AI harness for any model, including local LLMs.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    init = sub.add_parser("init", help="write lst-kit.toml and skills/ if they are missing")
    init.add_argument("--dir", default=".", help="directory to set up")

    run = sub.add_parser("run", help="one worker, one task")
    run.add_argument("task")
    run.add_argument("--config")
    run.add_argument("--workspace", default=".")
    run.add_argument("--mock", action="store_true", help="answer without a model or a key")
    run.add_argument("--text-tools", action="store_true", help="use TOOL/FINAL text for tool calls")

    skills = sub.add_parser("skills", help="list skill names and descriptions")
    skills.add_argument("--config")

    check = sub.add_parser("check", help="show providers and whether keys are set")
    check.add_argument("--config")

    usage = sub.add_parser("usage", help="print metered spend from the usage log")
    usage.add_argument("--path", default=".lst-kit/usage.jsonl")
    usage.add_argument("--prices")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "init":
            return _init(args)
        if args.cmd == "run":
            return _run(args)
        if args.cmd == "skills":
            return _skills(args)
        if args.cmd == "usage":
            return _usage(args)
        return _check(args)
    except HarnessError as exc:
        print(f"error: {exc}")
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
    (root / ".lst-kit").mkdir(exist_ok=True)
    config = load_config(config_path)
    ollama = config.providers.get("ollama")
    if ollama is not None and ollama.base_url:
        print(probe_base(ollama.base_url))
    print("next:")
    print("  lst-kit check")
    print("  lst-kit skills")
    print('  lst-kit run "Summarize what a Rojo project is" --mock')
    return 0


def _run(args) -> int:
    workspace = Path(args.workspace).resolve()
    config = _maybe_config(args.config)
    usage = UsageLog(workspace / ".lst-kit" / "usage.jsonl")
    skills = load_skills(_search_paths(config))
    prices = load_prices()
    meter = Meter(prices)
    budget_usd = None if config is None else config.budget_usd
    if args.mock:
        provider = MockProvider(["FINAL\nmock ok"])
        model = "mock"
        cheap_provider = None
        cheap_model = None
        max_steps = 4
        context_budget = 6000
    else:
        if config is None:
            config = load_config(None)
            budget_usd = config.budget_usd
        provider = build_provider(config.providers[config.provider], timeout=config.timeout)
        model = config.model
        cheap_provider = None
        cheap_model = None
        if config.cheap_provider:
            cheap_provider = build_provider(config.providers[config.cheap_provider], timeout=config.timeout)
            cheap_model = config.cheap_model
        max_steps = config.max_steps
        context_budget = config.context_budget
        budget_usd = config.budget_usd
    worker = Worker(
        name="main",
        provider=provider,
        model=model,
        workspace=workspace,
        skills=skills,
        gate=ApprovalGate(),
        usage=usage,
        cheap_provider=cheap_provider,
        cheap_model=cheap_model,
        max_steps=max_steps,
        context_budget=context_budget,
        stream=not args.mock,
        on_delta=None if args.mock else _delta,
        native_tools=not args.text_tools,
        meter=meter,
        budget_usd=budget_usd,
        job=usage.run_id,
    )
    result = worker.run(args.task)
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
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    prices = load_prices(Path(args.prices) if args.prices else None)
    print(meter_from_events(events, prices).render())
    return 0


def _skills(args) -> int:
    config = _maybe_config(args.config)
    index = load_skills(_search_paths(config))
    if not index.skills:
        print("(no skills)")
        return 0
    print(index.catalog())
    return 0


def _check(args) -> int:
    config = load_config(Path(args.config) if args.config else None)
    print(f"provider {config.provider} model {config.model}")
    print(f"cheap {config.cheap_provider} model {config.cheap_model}")
    for spec in config.providers.values():
        if spec.api_key_env:
            state = "set" if os.environ.get(spec.api_key_env) else "missing"
            key = f"key {spec.api_key_env} {state}"
        else:
            key = "no key"
        where = spec.base_url or spec.kind
        print(f"  {spec.name}: {spec.kind} {where} model {spec.model} ({key})")
    skills = load_skills(_search_paths(config))
    print(f"skills: {', '.join(skills.names()) or '(none)'}")
    return 0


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
