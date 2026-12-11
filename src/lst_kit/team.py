"""CLI wiring for the king agent and its workers."""

import re
from pathlib import Path

from lst_kit.agent import Worker
from lst_kit.approval import ApprovalGate
from lst_kit.config import build_provider, load_config, select_provider
from lst_kit.memory import workspace_memory
from lst_kit.meter import Meter, load_prices
from lst_kit.orchestrator import Orchestrator, Policy, format_transcript
from lst_kit.provider import MockProvider
from lst_kit.skills import load_skills
from lst_kit.types import HarnessError
from lst_kit.usage import UsageLog
from lst_kit.verification import VerificationReport, Verifier, load_checkpoint


def run_team(args) -> int:
    config = select_provider(load_config(Path(args.config) if args.config else None), args.provider)
    credentials = config.credential_filter()
    workspace = Path(args.workspace).resolve()
    if args.resume is not None and args.goal is not None:
        raise HarnessError("resume uses the goal from the saved run")
    checkpoint = load_checkpoint(workspace, args.resume) if args.resume is not None else None
    goal = checkpoint.goal if checkpoint is not None else args.goal
    if not goal or not goal.strip():
        raise HarnessError("workflow needs a goal or --resume RUN_ID")
    goal = credentials.prompt(goal)
    usage = UsageLog(workspace / ".lst-kit" / "usage.jsonl", credentials=credentials)
    verifier = None
    if args.verify or args.resume is not None:
        if config.verification is None:
            raise HarnessError("define [verification] and its checks in lst-kit.toml before running verification")
        verifier = Verifier(
            workspace, config.verification, usage.run_id, "[private]" if args.private else goal,
            resumed_from=args.resume, credentials=credentials,
        )
    if checkpoint is not None:
        assert verifier is not None
        report = verifier.check()
        if checkpoint.revision and report.revision and checkpoint.revision != report.revision:
            print("Verification inputs changed since the saved run.")
        _print_verification(verifier, report)
        return 0 if report.status == "verified" else 1
    if args.max_rounds < 1 or args.max_exchanges < 0:
        raise HarnessError("max rounds must be positive and max exchanges must be nonnegative")
    if args.jobs < 1:
        raise HarnessError("jobs must be positive")
    profiles = {}
    for value in args.worker or ["researcher", "editor"]:
        name, _, override = value.partition("=")
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name) or name in profiles or name in {"king", "orchestrator"}:
            raise HarnessError(f"invalid, duplicate, or reserved worker name: {name!r}")
        provider, _, model = override.partition("/")
        if override and (provider not in config.providers or not model):
            raise HarnessError(f"worker {name} must use a configured PROVIDER/MODEL")
        if not override and "=" in value:
            raise HarnessError(f"missing provider/model for worker {name}")
        profiles[name] = (provider or config.provider, model or config.model)

    meter = Meter(load_prices())
    skills = load_skills([*config.skill_paths, workspace / "skills", Path.home() / ".lst-kit" / "skills"])
    gate = ApprovalGate(always_allow=args.always_allow, credentials=credentials)
    codex_providers = {}

    def provider_for(name):
        spec = config.providers[name]
        if spec.kind != "codex":
            return build_provider(spec, timeout=config.timeout)
        if name not in codex_providers:
            codex_providers[name] = build_provider(spec, timeout=config.timeout)
        return codex_providers[name]

    memory = workspace_memory(workspace, goal, credentials, private=args.private, budget=config.context_budget)
    workers = {}
    for name, (provider, model) in profiles.items():
        workers[name] = Worker(
            name=name,
            provider=MockProvider([f"FINAL\n{name} completed the demonstration task."]) if args.mock
            else provider_for(provider),
            model="mock" if args.mock else model,
            workspace=workspace, skills=skills, gate=gate, usage=usage,
            peers=tuple(peer for peer in profiles if peer != name),
            max_steps=config.max_steps, context_budget=config.context_budget,
            native_tools=not args.text_tools, read_only=not args.allow_writes,
            lean=not args.full_context, meter=meter, budget_usd=config.budget_usd, job=usage.run_id,
            credentials=credentials, memory=memory,
        )

    if args.mock:
        if len(workers) > 1:
            handoffs = "\n".join(f"HANDOFF {name} {name}\nContribute one concise finding." for name in workers)
            assignment = f"BATCH\n{handoffs}"
        else:
            name = next(iter(workers))
            assignment = f"HANDOFF {name}\nSTEP {name}\nTASK\nContribute one concise finding."
        planner = MockProvider([assignment, "DONE\nMock workflow complete."])
    else:
        planner = provider_for(config.provider)
    result = Orchestrator(
        planner, workers, planner_model="mock" if args.mock else config.model,
        usage=usage, policy=Policy(max_exchanges=args.max_exchanges), max_rounds=args.max_rounds,
        context_budget=config.context_budget, meter=meter, compact_results=not args.full_context, jobs=args.jobs,
        verifier=verifier, credentials=credentials, memory=memory,
    ).run(goal)
    if result.text:
        print(result.text)
    if verifier is not None and result.verification is not None:
        _print_verification(verifier, result.verification)
    print(f"stop: {result.stop_reason}")
    if args.trace:
        print(format_transcript(result.transcript))
    print(usage.render())
    return 0 if result.ok else 1


def _print_verification(verifier: Verifier, report: VerificationReport) -> None:
    print(report.render())
    print(f"checkpoint {verifier.path.relative_to(verifier.workspace)}")
