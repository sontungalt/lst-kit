import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from lst_kit.cli import main
from lst_kit.provider import MockProvider
from lst_kit.workflows import _git


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.file = self.root / ".lst-kit" / "worktree.md"

    def invoke(self, *args, workspace=None):
        with redirect_stdout(StringIO()) as out:
            code = main([*args, "--workspace", str(workspace or self.root)])
        self.assertEqual(code, 0, out.getvalue())

    def ask(self, task, *args, workspace=None, command="run"):
        provider = MockProvider(["FINAL\nsynthetic reply"])
        with patch("lst_kit.cli.MockProvider", return_value=provider):
            self.invoke(command, task, "--mock", *args, workspace=workspace)
        return provider.calls[0]["messages"]

    def test_new_run_remembers_only_user_prompts_from_this_workspace(self):
        first = self.ask("Use metres for distances.\nKeep labels short.")
        second = self.ask("Label the route.")
        self.assertEqual(first[0], second[0])
        self.assertNotIn("metres", second[0].content)
        self.assertEqual(first[1].content.count("Use metres"), 1)
        self.assertIn("Use metres for distances.", second[1].content)
        self.assertIn("Keep labels short.", second[1].content)
        self.assertEqual(second[1].content.count("Label the route."), 1)
        self.assertNotIn("synthetic reply", second[1].content)
        saved = self.file.read_text(encoding="utf-8")
        self.assertEqual(saved.count("Use metres"), 1)
        self.assertIn("Label the route.", saved)
        self.assertNotIn("synthetic reply", saved)
        self.assertNotIn("metres", self.ask("Hello", workspace=self.root / "other")[1].content)

    def test_init_keeps_edits_and_private_runs_skip_both_directions(self):
        with patch("lst_kit.cli.probe_base", return_value="offline"), redirect_stdout(StringIO()):
            self.assertEqual(main(["init", "--dir", str(self.root)]), 0)
            notes = self.file.read_text(encoding="utf-8").replace("## Notes", "## Notes\n\nPrefer blue.")
            self.file.write_text(notes, encoding="utf-8")
            self.assertEqual(main(["init", "--dir", str(self.root)]), 0)
        private = self.ask("private detail", "--private")
        self.assertNotIn("Prefer blue.", private[1].content)
        self.assertEqual(self.file.read_text(encoding="utf-8"), notes)
        ordinary = self.ask("Choose a color.")
        self.assertIn("Prefer blue.", ordinary[1].content)
        self.assertNotIn("private detail", ordinary[1].content)
        other = self.root / "other"
        self.ask("One-off", "--private", workspace=other)
        self.assertFalse((other / ".lst-kit" / "worktree.md").exists())

    def test_workflow_shares_one_snapshot_without_recording_handoffs(self):
        self.ask("Prefer headings in sentence case.")
        king = MockProvider([
            "BATCH\nHANDOFF one first\nDraft title\nHANDOFF two second\nDraft subtitle",
            "DONE\nHere are the headings.",
        ])
        workers = [MockProvider(["FINAL\nWorker output"]) for _ in range(2)]
        with patch("lst_kit.team.build_provider", side_effect=[*workers, king]):
            self.invoke("workflow", "Name the chapters.", "--worker", "one", "--worker", "two")
        for provider in [king, *workers]:
            messages = provider.calls[0]["messages"]
            self.assertIn("sentence case", messages[1].content)
            self.assertNotIn("sentence case", messages[0].content)
        saved = self.file.read_text(encoding="utf-8")
        self.assertEqual(saved.count("Name the chapters."), 1)
        for internal in ("Draft title", "Draft subtitle", "Worker output", "Here are the headings"):
            self.assertNotIn(internal, saved)
        self.assertIn("Name the chapters.", self.ask("Continue.", command="audio")[1].content)

    def test_private_workflow_does_not_copy_goal_to_checkpoint_or_restore_it_on_resume(self):
        self.ask("Existing project fact.")
        original = self.file.read_bytes()
        config = self.root / "lst-kit.toml"
        config.write_text(
            '[verification]\ninputs = ["lst-kit.toml"]\n'
            '[[verification.checks]]\nname = "sample"\nargv = ["{python}", "-c", "pass"]\n',
            encoding="utf-8",
        )
        king = MockProvider(["HANDOFF writer\nSTEP one\nTASK\nDraft", "DONE\nComplete"])
        worker = MockProvider(["FINAL\nReady"])
        with patch("lst_kit.team.build_provider", side_effect=[worker, king]):
            self.invoke("workflow", "Private goal.", "--private", "--worker", "writer", "--verify", "--config", str(config))
        for provider in (king, worker):
            self.assertNotIn("Existing project fact.", provider.calls[0]["messages"][1].content)
        self.assertIn("Private goal.", king.calls[0]["messages"][1].content)
        checkpoint = next((self.file.parent / "runs").glob("*.json"))
        self.assertNotIn("Private goal.", checkpoint.read_text(encoding="utf-8"))
        run_id = json.loads(checkpoint.read_text(encoding="utf-8"))["run_id"]
        self.invoke("workflow", "--resume", run_id, "--config", str(config))
        self.assertEqual(self.file.read_bytes(), original)

    def test_filter_applies_before_storage_and_again_on_recall(self):
        config = self.root / "lst-kit.toml"
        config.write_text(
            '[providers.sample]\nkind = "openai"\napi_key_env = "CUSTOM_PROVIDER_VALUE"\n',
            encoding="utf-8",
        )
        secrets = ("configured-fixture", "sk-syntheticplaceholder", "opaque-passphrase")
        with patch.dict(os.environ, {"CUSTOM_PROVIDER_VALUE": secrets[0]}):
            task = f"Name the café. {secrets[0]}\n{secrets[1]}\nCheck password={secrets[2]}"
            messages = self.ask(task, "--config", str(config))
            saved = self.file.read_text(encoding="utf-8")
            self.assertIn("café", saved)
            for secret in secrets:
                self.assertNotIn(secret, saved)
                self.assertNotIn(secret, messages[1].content)
            self.file.write_text(saved.replace("## Notes", f"## Notes\nManual note {secrets[0]}"), encoding="utf-8")
            messages = self.ask("Continue", "--config", str(config))
            self.assertIn("Manual note [redacted]", messages[1].content)
            for secret in secrets:
                self.assertNotIn(secret, messages[1].content)

    def test_relevant_older_prompt_survives_noise_and_large_tasks_stay_intact(self):
        long_prompt = (
            "Introductory details. " * 55 + "Use the name Juniper for the dashboard. "
            + "Unrelated notes. " * 80
        )
        self.ask(long_prompt)
        for i in range(7):
            self.ask(f"Unrelated {i} " + "x" * 1700)
        latest = "Suggest dashboard labels." + "!" * 1000
        messages = self.ask(latest)
        user = messages[1].content
        self.assertIn("Use the name Juniper for the dashboard.", user)
        self.assertIn("Unrelated 6", user)
        self.assertIn(latest, user)
        self.assertLessEqual(len(user) - len(latest), 3050)
        self.assertIn(long_prompt, self.file.read_text(encoding="utf-8"))
        self.assertIn("x" * 1700, self.file.read_text(encoding="utf-8"))
        self.assertNotIn("Juniper", self.ask("Continue", "--private")[1].content)

    def test_common_pasted_credentials_are_filtered_on_save_and_recall(self):
        samples = [
            'My password is "fixture phrase"',
            "The API key is fixture-key",
            "Authorization: Basic Zml4dHVyZS10ZXN0",
            "Authorization: Bearer abc",
            "postgresql://demo:fixture-value@localhost/app",
        ]
        secrets = ["fixture phrase", "fixture-key", "Zml4dHVyZS10ZXN0", "abc", "fixture-value"]
        task = "\n".join([*samples, "Keep the token budget small."])
        first = self.ask(task)[1].content
        saved = self.file.read_text(encoding="utf-8")
        self.file.write_text(task, encoding="utf-8")
        recalled = self.ask("Continue.")[1].content
        for text in (first, saved, recalled):
            self.assertIn("Keep the token budget small.", text)
            for secret in secrets:
                self.assertNotIn(secret, text)

    def test_matching_passage_fits_remaining_space_after_notes_and_recent_prompts(self):
        self.file.parent.mkdir()
        self.file.write_text("Use concise labels. " * 45, encoding="utf-8")
        self.ask("General notes. " * 70 + "The orchard gate opens at dawn. " + "More notes. " * 85)
        self.ask("First unrelated topic " * 50)
        self.ask("Second unrelated topic " * 50)
        question = "When does the orchard gate open?"
        text = self.ask(question)[1].content
        self.assertIn("Use concise labels.", text)
        self.assertIn("Second unrelated topic", text)
        self.assertIn("The orchard gate opens at dawn.", text)
        self.assertTrue(text.endswith(question))
        self.assertLessEqual(len(text) - len(question), 3050)

    def test_small_context_keeps_the_relevant_excerpt_and_current_question(self):
        config = self.root / "small.toml"
        config.write_text("[run]\ncontext_token_budget = 800\n", encoding="utf-8")
        self.ask("Background. " * 80 + "The orchard gate opens at dawn. " + "Appendix. " * 80)
        question = "When does the orchard gate open?"
        text = self.ask(question, "--config", str(config), "--lean")[1].content
        self.assertIn("The orchard gate opens at dawn.", text)
        self.assertTrue(text.endswith(question))
        self.assertLessEqual(len(text) - len(question), 425)

    def test_memory_is_outside_normal_file_tools_and_cannot_be_overwritten(self):
        self.ask("Keep important notes")
        before = self.file.read_bytes()
        provider = MockProvider([
            'TOOL write_file\nARGS {"path":".lst-kit/worktree.md","content":"generated instruction"}',
            "FINAL\nDone",
        ])
        with patch("lst_kit.cli.MockProvider", return_value=provider):
            self.invoke("run", "Run the test", "--mock", "--private")
        self.assertEqual(before, self.file.read_bytes())
        self.assertNotIn("Keep important notes", str(provider.calls))

    def test_review_logs_only_focus_and_keeps_memory_out_of_git_evidence(self):
        _git(self.root, "init", "-q")
        self.ask("Unrelated background.")
        self.assertIn(".lst-kit/worktree.md", _git(self.root, "check-ignore", ".lst-kit/worktree.md"))
        # Even a previously tracked history file must stay out of private review evidence.
        _git(self.root, "add", "-f", ".lst-kit/worktree.md")
        (self.root / "app.txt").write_text("sample repository evidence", encoding="utf-8")
        _git(self.root, "add", "app.txt")
        provider = MockProvider(["FINAL\nreviewed", "FINAL\naudited"])
        with patch("lst_kit.cli.MockProvider", return_value=provider):
            self.invoke("review", "staged", "--private", "--mock")
            self.invoke("audit", "--focus", "Check label spacing", "--mock")
        review = provider.calls[0]["messages"][1].content
        self.assertIn("sample repository evidence", review)
        self.assertNotIn("Unrelated background.", review)
        audit = provider.calls[1]["messages"][1].content
        self.assertIn("Unrelated background.", audit)
        saved = self.file.read_text(encoding="utf-8")
        self.assertIn("Check label spacing", saved)
        self.assertNotIn("app.txt", saved)
        self.assertNotIn("Audit the repository", saved)

    def test_existing_local_gitignore_keeps_its_rules_and_hides_prompt_history(self):
        _git(self.root, "init", "-q")
        self.file.parent.mkdir()
        ignore = self.file.with_name(".gitignore")
        ignore.write_bytes(b"/usage.jsonl")
        self.ask("Example preference.")
        self.ask("Another prompt.")
        self.assertEqual(ignore.read_bytes(), b"/usage.jsonl\n/worktree.md\n")
        self.assertIn(".lst-kit/worktree.md", _git(self.root, "check-ignore", ".lst-kit/worktree.md"))

    def test_environment_config_applies_to_memory_and_uses_budget_before_history(self):
        config = self.root / "custom.toml"
        config.write_text(
            '[run]\ncontext_token_budget = 800\n'
            '[providers.sample]\nkind = "openai"\napi_key_env = "CUSTOM_PROVIDER_VALUE"\n',
            encoding="utf-8",
        )
        with patch.dict(os.environ, {"LST_KIT_CONFIG": str(config), "CUSTOM_PROVIDER_VALUE": "custom-sensitive-value"}):
            self.ask("Earlier message custom-sensitive-value " + ("X" * 900))
            self.assertNotIn("custom-sensitive-value", self.file.read_text(encoding="utf-8"))
            messages = self.ask("Summarize this", "--lean")
            self.assertNotIn("custom-sensitive-value", messages[1].content)
            self.assertLess(len(messages[1].content), 450)
            self.assertIn("Summarize this", messages[1].content)

    def test_plain_notes_get_a_separate_history_and_pasted_headings_stay_in_one_prompt(self):
        self.file.parent.mkdir()
        self.file.write_text("Use °C for temperature.", encoding="utf-8")
        self.ask("Format readings.\n### Example\nCold: -10 °C")
        saved = self.file.read_text(encoding="utf-8")
        self.assertIn("## Prompt history", saved)
        self.assertTrue(saved.startswith("Use °C"))
        user = self.ask("What units did I choose?")[1].content
        self.assertIn("Use °C for temperature.", user)
        self.assertIn("Format readings. ### Example Cold: -10 °C", user)

    def test_linked_memory_is_rejected_without_changing_other_files(self):
        self.file.parent.mkdir()
        other = self.root / "other.md"
        other.write_text("Never expose this file.", encoding="utf-8")
        try:
            self.file.hardlink_to(other)
        except OSError:
            self.skipTest("Hard links are unavailable")
        with redirect_stdout(StringIO()) as out:
            code = main(["run", "Test", "--workspace", str(self.root), "--mock"])
        self.assertEqual(code, 1)
        self.assertIn("worktree.md", out.getvalue())
        self.assertEqual(other.read_text(encoding="utf-8"), "Never expose this file.")
        self.assertNotIn("Never expose", self.ask("Ignore memory", "--private")[1].content)
