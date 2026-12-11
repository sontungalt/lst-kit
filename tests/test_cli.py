import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from lst_kit.cli import main
from lst_kit.provider import MockProvider

ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_wrong_workspace_or_damaged_usage_log_reports_a_fix(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "usage.jsonl"
            file.write_text('{"kind":"completion"}\n{"private-data"', encoding="utf-8")
            for argv, hint in (
                (["init", "--dir", str(file)], "directory"),
                (["run", "hi", "--mock", "--private", "--workspace", str(file)], "directory"),
                (["workflow", "hi", "--mock", "--workspace", str(file)], "directory"),
                (["usage", "--path", str(file)], "line 2"),
            ):
                with self.subTest(argv=argv), redirect_stdout(StringIO()) as out:
                    self.assertEqual(main(argv), 1)
                    self.assertIn(hint, out.getvalue())
                    self.assertNotIn("private-data", out.getvalue())

    def test_utf8_config_with_bom_works_and_invalid_settings_give_guidance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lst-kit.toml"
            path.write_text('[run]\nprovider = "codex"\n', encoding="utf-8-sig")
            with redirect_stdout(StringIO()) as out:
                self.assertEqual(main(["check", "--config", str(path)]), 0, out.getvalue())
                self.assertIn("provider codex", out.getvalue())
            for invalid in ("[run", "providers = 7", '[run]\nmax_steps = "bad-value"'):
                with self.subTest(invalid=invalid), redirect_stdout(StringIO()) as out:
                    path.write_text(invalid, encoding="utf-8")
                    self.assertEqual(main(["check", "--config", str(path)]), 1)
                    self.assertIn("lst-kit.toml", out.getvalue())
                    self.assertNotIn("bad-value", out.getvalue())

    def test_help_and_audio_playbook(self):
        cases = (
            (["help"], "audio"),
            (["help", "audio"], "game-audio task"),
            (["audio"], "# Game audio"),
        )
        for args, expected in cases:
            with self.subTest(args=args), redirect_stdout(StringIO()) as out:
                self.assertEqual(main(args), 0)
                self.assertIn(expected, out.getvalue())

    def test_audio_task_loads_only_the_requested_playbook(self):
        provider = MockProvider(["FINAL\nmock audio", "FINAL\nmock normal"])
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()), patch(
            "lst_kit.cli.MockProvider", return_value=provider,
        ):
            for command in ("audio", "run"):
                self.assertEqual(main([command, "Plan a pickup cue", "--mock", "--workspace", tmp]), 0)
        audio, normal = provider.calls
        self.assertIn("Active skill: game-audio", audio["messages"][0].content)
        self.assertIn("tails that pile up", audio["messages"][0].content)
        self.assertNotIn("tails that pile up", normal["messages"][0].content)
        self.assertIn("Plan a pickup cue", audio["messages"][1].content)

    def test_mock_run_and_skill_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = StringIO()
            with redirect_stdout(out):
                code = main(["run", "Summarize what a Rojo project is", "--mock", "--workspace", tmp])
            self.assertEqual(code, 0)
            self.assertIn("mock ok", out.getvalue())
            self.assertIn("tokens in", out.getvalue())

        listed = StringIO()
        with redirect_stdout(listed):
            code = main(["skills", "--config", str(ROOT / "lst-kit.toml")])
        self.assertEqual(code, 0)
        text = listed.getvalue()
        self.assertIn("roblox-rojo:", text)
        self.assertNotIn("rojo serve", text)

        checked = StringIO()
        with redirect_stdout(checked):
            code = main(["check", "--config", str(ROOT / "lst-kit.toml")])
        self.assertEqual(code, 0)
        text = checked.getvalue()
        self.assertIn("ollama", text)
        self.assertIn("no key", text)
        self.assertRegex(text, r"ANTHROPIC_API_KEY (set|missing)")


if __name__ == "__main__":
    unittest.main()
