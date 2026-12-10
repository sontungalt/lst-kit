import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from lst_kit.cli import main
from lst_kit.provider import MockProvider

ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_text_tools_flag_controls_native_tool_definitions(self):
        provider = Mock(wraps=MockProvider(["PONG", "PONG"]))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("lst_kit.cli.build_provider", return_value=provider),
            redirect_stdout(StringIO()),
        ):
            args = ["run", "say PONG", "--config", str(ROOT / "lst-kit.toml"), "--workspace", tmp]
            for flags, native in (([], True), (["--text-tools"], False)):
                with self.subTest(flags=flags):
                    self.assertEqual(main([*args, *flags]), 0)
                    self.assertEqual(bool(provider.complete.call_args.kwargs["tools"]), native)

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
