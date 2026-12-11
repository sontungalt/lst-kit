import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from lst_kit.cli import main
from lst_kit.provider import MockProvider
from lst_kit.workflows import _git


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.repo = Path(self.enterContext(tempfile.TemporaryDirectory()))
        _git(self.repo, "init", "-q")
        self.file = self.repo / "app.txt"
        self.file.write_text("old value\n", encoding="utf-8")
        _git(self.repo, "add", "app.txt")
        _git(self.repo, "-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-qm", "initial")

    def invoke(self, *args):
        out = StringIO()
        with redirect_stdout(out):
            code = main([*args, "--workspace", str(self.repo)])
        return code, out.getvalue()

    def test_download_without_git_history_explains_the_required_workspace(self):
        with tempfile.TemporaryDirectory() as folder:
            for command in (["review", "--mock"], ["audit", "--mock"], ["debt"]):
                with self.subTest(command=command), redirect_stdout(StringIO()) as out:
                    code = main([*command, "--workspace", folder])
                    self.assertEqual(code, 1)
                    self.assertIn("--workspace", out.getvalue())
                    self.assertIn("Git", out.getvalue())
                    self.assertLess(len(out.getvalue()), 300)

    def test_review_uses_git_diff_and_ultra_blocks_writes(self):
        self.file.write_text("staged value\n", encoding="utf-8")
        _git(self.repo, "add", "app.txt")
        self.file.write_text("working value\n", encoding="utf-8")
        provider = MockProvider([
            'TOOL write_file\nARGS {"path": "app.txt", "content": "unwanted"}',
            "FINAL\nfindings",
        ])
        with patch("lst_kit.cli.MockProvider", return_value=provider):
            code, out = self.invoke("ultra", "review", "staged", "--mock")
        self.assertEqual(code, 0, out)
        self.assertIn("findings", out)
        first = provider.calls[0]["messages"][1].content
        self.assertIn("Review mode: ultra", first)
        self.assertIn("+staged value", first)
        self.assertNotIn("working value", first)
        self.assertIn("BLOCKED", provider.calls[1]["messages"][-1].content)
        self.assertEqual(self.file.read_text(encoding="utf-8"), "working value\n")

    def test_audit_inventories_files_and_debt_reports_locations(self):
        self.file.write_text("# shortcut: replace fixture when parser lands\n", encoding="utf-8")
        provider = MockProvider(["FINAL\naudit complete"])
        with patch("lst_kit.cli.MockProvider", return_value=provider):
            code, out = self.invoke("audit", "--mode", "lite", "--mock")
        self.assertEqual(code, 0, out)
        prompt = provider.calls[0]["messages"][1].content
        self.assertIn("Audit the repository", prompt)
        self.assertIn("app.txt", prompt)
        self.assertIn("Review mode: lite", prompt)
        code, out = self.invoke("debt")
        self.assertEqual(code, 0)
        self.assertIn("app.txt:1:# shortcut:", out)

    def test_clean_review_uses_no_model(self):
        with patch("lst_kit.cli.build_provider") as build:
            code, out = self.invoke("review")
        build.assert_not_called()
        self.assertEqual(code, 0)
        self.assertIn("No changes to review", out)

    def test_usage_aliases_show_logged_measurements(self):
        log = self.repo / "usage.jsonl"
        log.write_text('{"kind":"completion","model":"mock","input_tokens":5,"output_tokens":2}\n', encoding="utf-8")
        for command in ("gain", "band"):
            with self.subTest(command=command), redirect_stdout(StringIO()) as out:
                self.assertEqual(main([command, "--path", str(log)]), 0)
                self.assertIn("calls 1", out.getvalue())
