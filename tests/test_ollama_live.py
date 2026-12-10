"""Opt-in smoke test for an installed model served by Ollama."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

from lst_kit.config import load_config


# A model can emit a tool call even when the prompt asks for a single word.
_SMOKE_CLI = """\
import runpy
from unittest.mock import patch

with patch("lst_kit.agent.Toolbox.execute", side_effect=AssertionError("unexpected tool call in smoke test")):
    runpy.run_module("lst_kit", run_name="__main__", alter_sys=True)
"""


@unittest.skipUnless(
    os.environ.get("LST_KIT_LIVE_OLLAMA") == "1",
    "set LST_KIT_LIVE_OLLAMA=1 to run against Ollama",
)
class OllamaSmokeTest(unittest.TestCase):
    def test_local_model_answers_through_cli(self):
        model = os.environ.get("LST_KIT_OLLAMA_MODEL", "llama3.2")
        with tempfile.TemporaryDirectory(prefix="lst-kit-ollama-") as tmp:
            workspace = Path(tmp).resolve()
            config = workspace / "lst-kit.toml"
            config.write_text(
                f"""\
[run]
provider = "ollama"
max_steps = 1

[providers.ollama]
kind = "openai"
base_url = "http://127.0.0.1:11434/v1"
model = {json.dumps(model)}
""",
                encoding="utf-8",
            )
            host = load_config(config).providers["ollama"].base_url.removesuffix("/v1")
            version_url = f"{host}/api/version"
            try:
                with urllib.request.urlopen(version_url, timeout=5) as response:
                    version = json.load(response)
            except (OSError, ValueError) as exc:
                self.fail(f"Could not read {version_url} ({exc}). Check OLLAMA_HOST and `ollama serve`.")
            self.assertIsInstance(version, dict)
            self.assertIsInstance(version.get("version"), str, f"Expected an Ollama version from {host}")
            self.assertTrue(version["version"], f"Expected an Ollama version from {host}")

            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    _SMOKE_CLI,
                    "run",
                    "Reply with the single word PONG. Do not call any tools.",
                    "--config",
                    str(config),
                    "--text-tools",
                ],
                cwd=workspace,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            cli_output = f"CLI stdout was {result.stdout!r}\nCLI stderr was {result.stderr!r}"
            self.assertEqual(result.returncode, 0, f"{cli_output}\nCheck `ollama pull {model}` on {host}.")
            answer = result.stdout.partition("\nrun ")[0].strip()
            self.assertRegex(answer, r"(?i)^pong[.!]?$", cli_output)

            log = workspace / ".lst-kit" / "usage.jsonl"
            self.assertTrue(log.is_file(), f"Expected a usage log at {log}")
            events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            completions = [event for event in events if event["kind"] == "completion"]
            self.assertEqual(len(completions), 1, events)
            completion = completions[0]
            self.assertEqual(completion["provider"], "ollama")
            self.assertEqual(completion["model"], model)
            self.assertFalse(completion["estimated"], completion)
            self.assertGreater(completion["input_tokens"], 0)
            self.assertGreater(completion["output_tokens"], 0)
            print(
                f"Ollama {version['version']} / {model} replied {answer!r} "
                f"({completion['input_tokens']} input tokens, {completion['output_tokens']} output tokens)."
            )
