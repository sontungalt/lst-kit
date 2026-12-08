#!/usr/bin/env python3
"""Orchestrator with two workers.

The model is llama3.2, through Ollama's OpenAI-compatible endpoint.

    ollama pull llama3.2
    ollama serve
    python examples/orchestrator_ollama.py

The same script with no model, which is what tests run:

    python examples/orchestrator_ollama.py --mock

Use a different model per worker by setting the env vars (both default to llama3.2):

    DESIGNER_MODEL=llama3.2 SCRIPTER_MODEL=qwen2.5-coder:1.5b python examples/orchestrator_ollama.py

PLANNER_MODEL chooses the orchestrator's model. OLLAMA_HOST overrides http://127.0.0.1:11434.
"""

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anyharness.agent import Worker
from anyharness.approval import ApprovalGate
from anyharness.orchestrator import Orchestrator, format_transcript
from anyharness.provider import MockProvider, OpenAICompatProvider
from anyharness.skills import load_skills
from anyharness.usage import UsageLog

MODEL = "llama3.2"
GOAL = (
    "Design a Roblox coin pickup in two short lines: what the part looks like, "
    "and the Luau function a touch should call. The designer asks the scripter "
    "for the function name. Do not write or delete files."
)

# Scripted replies for --mock. The scripter reads a noisy build log so compression runs for real.
PLANNER_REPLIES = [
    "HANDOFF designer\nSTEP pickup\nTASK\n"
    "Design a coin pickup. Ask scripter for one Luau function name. Do not write files.\n",
    "DONE\nA yellow neon cylinder named Coin. Touching it calls collectCoin.\n",
]
DESIGNER_REPLIES = [
    "FINAL\nASK scripter: Name one Luau function for a coin pickup.",
    "FINAL\nYellow neon cylinder named Coin. Function collectCoin.",
]
SCRIPTER_REPLIES = [
    'TOOL read_file\nARGS {"path": "fixtures/rojo-build.log"}',
    "FINAL\nfunction collectCoin(player: Player)",
]


def ollama_url() -> str:
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip().rstrip("/")
    if host.endswith("/v1"):
        return host
    return host + "/v1"


def fill_workspace(work: Path) -> None:
    dest = work / "fixtures"
    dest.mkdir()
    shutil.copy(ROOT / "examples" / "fixtures" / "rojo-build.log", dest / "rojo-build.log")


def main() -> int:
    parser = argparse.ArgumentParser(description="Two workers and one orchestrator.")
    parser.add_argument("--mock", action="store_true", help="use scripted replies, no Ollama")
    args = parser.parse_args()

    designer_model = os.environ.get("DESIGNER_MODEL", MODEL)
    scripter_model = os.environ.get("SCRIPTER_MODEL", MODEL)
    planner_model = os.environ.get("PLANNER_MODEL", MODEL)
    usage = UsageLog(Path.cwd() / ".anyharness" / "usage.jsonl")
    skills = load_skills([ROOT / "skills", Path.home() / ".anyharness" / "skills"])
    gate = ApprovalGate()

    with tempfile.TemporaryDirectory(prefix="anyharness-") as temporary:
        work = Path(temporary)
        fill_workspace(work)
        if args.mock:
            planner = MockProvider(PLANNER_REPLIES)
            designer_provider = MockProvider(DESIGNER_REPLIES)
            scripter_provider = MockProvider(SCRIPTER_REPLIES)
        else:
            url = ollama_url()
            planner = OpenAICompatProvider("ollama", url)
            designer_provider = OpenAICompatProvider("ollama", url)
            scripter_provider = OpenAICompatProvider("ollama", url)

        workers = {
            "designer": Worker(
                name="designer",
                provider=designer_provider,
                model=designer_model,
                workspace=work,
                skills=skills,
                gate=gate,
                usage=usage,
                peers=("scripter",),
                max_steps=6,
                temperature=0,
            ),
            "scripter": Worker(
                name="scripter",
                provider=scripter_provider,
                model=scripter_model,
                workspace=work,
                skills=skills,
                gate=gate,
                usage=usage,
                peers=("designer",),
                max_steps=6,
                temperature=0,
            ),
        }
        result = Orchestrator(
            planner,
            workers,
            planner_model=planner_model,
            usage=usage,
            temperature=0,
        ).run(GOAL)

    print(f"stop: {result.stop_reason}")
    print(f"designer model: {designer_model}")
    print(f"scripter model: {scripter_model}")
    print(format_transcript(result.transcript))
    print(result.usage.render())
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
