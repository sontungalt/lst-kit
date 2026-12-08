import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from anyharness.cli import main

ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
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
            code = main(["skills", "--config", str(ROOT / "anyharness.toml")])
        self.assertEqual(code, 0)
        text = listed.getvalue()
        self.assertIn("roblox-rojo:", text)
        self.assertNotIn("rojo serve", text)

        checked = StringIO()
        with redirect_stdout(checked):
            code = main(["check", "--config", str(ROOT / "anyharness.toml")])
        self.assertEqual(code, 0)
        text = checked.getvalue()
        self.assertIn("ollama", text)
        self.assertIn("no key", text)
        self.assertRegex(text, r"ANTHROPIC_API_KEY (set|missing)")


if __name__ == "__main__":
    unittest.main()
