"""Run a disposable workspace memory check from the downloaded preview."""
import sys

if sys.version_info < (3, 11):
    raise SystemExit("Please use Python 3.11 or newer.")

import argparse
import os
import secrets
import subprocess
import tempfile
from contextlib import chdir
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def offline(workspace):
    import unittest
    from unittest.mock import patch
    from tests.test_memory import MemoryTests

    checks = [
        ("Remember a preference across runs in the same project",
         "test_new_run_remembers_only_user_prompts_from_this_workspace"),
        ("Leave private requests out of the file",
         "test_init_keeps_edits_and_private_runs_skip_both_directions"),
        ("Filter example credentials before saving and recalling",
         "test_filter_applies_before_storage_and_again_on_recall"),
        ("Recover 'Juniper' from the middle of an older dashboard request",
         "test_relevant_older_prompt_survives_noise_and_large_tasks_stay_intact"),
    ]
    print("Offline check using the real harness with simulated model replies.")
    # Run the bundled fixtures independently of the caller's config, keys and skill folders.
    env = {k: v for k, v in os.environ.items() if k.upper() in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR"}}
    env.update(HOME=str(workspace), USERPROFILE=str(workspace))
    with chdir(workspace), patch.dict(os.environ, env, clear=True):
        for label, method in checks:
            result = unittest.TestResult()
            MemoryTests(method).run(result)
            if result.errors or result.failures:
                print((result.errors + result.failures)[0][1])
                raise SystemExit("FAIL   " + label)
            print("PASS   " + label)


def live(workspace):
    print("Live check using your Codex sign-in and three short example requests.")
    config = workspace / "fixture.toml"
    config.write_text('[run]\nprovider="codex"\n[providers.codex]\nkind="codex"\nmodel="default"\n', encoding="utf-8")
    code = "LEAF-" + secrets.token_hex(3).upper()
    question = ("What is this project's sample label? Reply only with the label, "
                "or UNKNOWN if you have no record. Answer directly without tools or delegation.")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8")
    for prompt, private, expected in [
        (f"Our project sample label is {code}. Reply only OK without using tools or delegation.", False, "OK"),
        (question, False, code),
        (question, True, "UNKNOWN"),
    ]:
        args = [sys.executable, "-m", "lst_kit", "workflow", "--worker", "reader",
                "--config", str(config), "--workspace", str(workspace), "--max-rounds", "2"]
        if private:
            args.append("--private")
        print("Private request" if private else "Regular request", "-", prompt, flush=True)
        proc = subprocess.run([*args, prompt], cwd=workspace, env=env, capture_output=True, encoding="utf-8")
        if proc.returncode:
            reason = proc.stdout.partition("\nstop: ")[0].strip() or proc.stderr.strip() or "Could not run Codex."
            raise SystemExit(f"{reason}\nFor the offline check, run try_memory.py without --codex.")
        answer = proc.stdout.partition("\nstop: ")[0].strip()
        print("Model reply -", answer)
        if answer.strip(".").casefold() != expected.casefold():
            raise SystemExit(f"Unexpected reply. Expected {expected}.")
    print("PASS   A fresh session recalled the label and a private session did not.")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codex", action="store_true", help="use your signed-in Codex CLI for three live requests")
    options = parser.parse_args()
    if not (ROOT / "src/lst_kit/cli.py").is_file() or not (ROOT / "tests/test_memory.py").is_file():
        raise SystemExit("Extract the whole preview ZIP and keep try_memory.py beside the src and tests folders.")
    print("Regular runs save filtered prompts in .lst-kit/worktree.md and reuse relevant excerpts.")
    print("Use --private with lst-kit to skip reading and saving project memory for one request.")
    with tempfile.TemporaryDirectory(prefix="lst-kit-try-") as folder:
        if options.codex:
            live(Path(folder))
        else:
            offline(Path(folder))
    print("Done. The temporary project has been removed.")
