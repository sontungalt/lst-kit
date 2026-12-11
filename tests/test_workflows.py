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

    def test_private_review_skips_tracked_harness_logs_and_checkpoints(self):
        state = self.repo / ".lst-kit"
        (state / "runs").mkdir(parents=True)
        (state / "runs" / "example.json").write_text('{"goal":"prior prompt"}', encoding="utf-8")
        (state / "usage.jsonl").write_text('{"model":"private model"}\n', encoding="utf-8")
        _git(self.repo, "add", "-f", ".lst-kit")
        provider = MockProvider(["FINAL\nreviewed"])
        with patch("lst_kit.cli.MockProvider", return_value=provider):
            code, out = self.invoke("review", "staged", "--private", "--mock")
        self.assertEqual(len(provider.calls), 0)
        self.assertEqual(code, 0, out)
        self.assertIn("No changes to review", out)

    def test_pr_review_excludes_harness_files_before_truncation(self):
        diff = (
            'diff --git "a/our app/.LST-KIT/worktree.md" "b/our app/.LST-KIT/worktree.md"\n'
            '@@ -0,0 +1 @@\n+prior prompt ' + 'x' * 13_000 + '\n'
            'diff --git a/app.txt b/app.txt\n@@ -0,0 +1 @@\n+visible change\n'
            'diff --git a/.lst-kit/runs/one.json b/.lst-kit/runs/one.json\n'
            '@@ -0,0 +1 @@\n+previous goal\n'
        )
        provider = MockProvider(["FINAL\nreviewed"])
        with (
            patch("lst_kit.workflows.shutil.which", return_value="gh"),
            patch("lst_kit.workflows._capture", return_value=diff),
            patch("lst_kit.cli.MockProvider", return_value=provider),
        ):
            code, out = self.invoke("review", "https://github.com/example/project/pull/1", "--private", "--mock")
        self.assertEqual(code, 0, out)
        prompt = provider.calls[0]["messages"][1].content
        self.assertNotIn("prior prompt", prompt)
        self.assertNotIn("previous goal", prompt)
        self.assertIn("visible change", prompt)

    def test_subfolder_review_stays_inside_the_selected_project(self):
        for folder in ("alpha", "beta"):
            project = self.repo / folder
            (project / ".lst-kit").mkdir(parents=True)
            (project / ".lst-kit/worktree.md").write_text(f"{folder} history", encoding="utf-8")
            (project / "app.txt").write_text(f"{folder} change", encoding="utf-8")
        _git(self.repo, "add", "-f", "alpha", "beta")
        provider = MockProvider(["FINAL\nreviewed"])
        with patch("lst_kit.cli.MockProvider", return_value=provider), redirect_stdout(StringIO()) as out:
            code = main(["review", "staged", "--workspace", str(self.repo / "alpha"), "--private", "--mock"])
        self.assertEqual(code, 0, out.getvalue())
        prompt = provider.calls[0]["messages"][1].content
        self.assertIn("alpha change", prompt)
        self.assertIn("+++ b/app.txt", prompt)
        self.assertNotIn("alpha history", prompt)
        self.assertNotIn("beta", prompt)

    def test_usage_aliases_show_logged_measurements(self):
        log = self.repo / "usage.jsonl"
        log.write_text('{"kind":"completion","model":"mock","input_tokens":5,"output_tokens":2}\n', encoding="utf-8")
        for command in ("gain", "band"):
            with self.subTest(command=command), redirect_stdout(StringIO()) as out:
                self.assertEqual(main([command, "--path", str(log)]), 0)
                self.assertIn("calls 1", out.getvalue())
