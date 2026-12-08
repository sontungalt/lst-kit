"""Command line. `lst-kit run`, `skills`, and `check`."""

import argparse
import os
from pathlib import Path

from lst_kit.agent import Worker
from lst_kit.approval import ApprovalGate
from lst_kit.config import build_provider, load_config
from lst_kit.provider import MockProvider
from lst_kit.skills import load_skills
from lst_kit.types import HarnessError
from lst_kit.usage import UsageLog


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lst-kit",
        description="lst-kit: an open-source AI harness for any model, including local LLMs.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="one worker, one task")
    run.add_argument("task")
    run.add_argument("--config")
    run.add_argument("--workspace", default=".")
    run.add_argument("--mock", action="store_true", help="answer without a model or a key")

    skills = sub.add_parser("skills", help="list skill names and descriptions")
    skills.add_argument("--config")

    check = sub.add_parser("check", help="show providers and whether keys are set")
    check.add_argument("--config")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "run":
            return _run(args)
        if args.cmd == "skills":
            return _skills(args)
        return _check(args)
    except HarnessError as exc:
        print(f"error: {exc}")
        return 1


def _run(args) -> int:
    workspace = Path(args.workspace).resolve()
    config = _maybe_config(args.config)
    usage = UsageLog(workspace / ".lst-kit" / "usage.jsonl")
    skills = load_skills(_search_paths(config))
    if args.mock:
        provider = MockProvider(["FINAL\nmock ok"])
        model = "mock"
        cheap_provider = None
        cheap_model = None
        max_steps = 4
        budget = 6000
    else:
        if config is None:
            config = load_config(None)
        provider = build_provider(config.providers[config.provider], timeout=config.timeout)
        model = config.model
        cheap_provider = None
        cheap_model = None
        if config.cheap_provider:
            cheap_provider = build_provider(config.providers[config.cheap_provider], timeout=config.timeout)
            cheap_model = config.cheap_model
        max_steps = config.max_steps
        budget = config.context_budget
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
        context_budget=budget,
    )
    result = worker.run(args.task)
    print(result.text)
    print(usage.render())
    return 0 if result.ok else 1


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
