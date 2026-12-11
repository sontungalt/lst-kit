import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from lst_kit.cli import main
from lst_kit.provider import MockProvider
from lst_kit.verification import Check, VerificationSpec, Verifier


class VerificationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.candidate = self.root / "candidate.txt"
        self.candidate.write_text("broken", encoding="utf-8")
        (self.root / "accept.py").write_text(
            "import os\n"
            "from pathlib import Path\n"
            "assert 'LST_KIT_TEST_PRIVATE' not in os.environ\n"
            "assert Path('candidate.txt').read_text() == 'ready', 'expected ready candidate'\n"
            "Path('check-only.txt').write_text('scratch artifact')\n"
            "print('candidate meets acceptance')\n",
            encoding="utf-8",
        )
        config = self.root / "lst-kit.toml"
        config.write_text(
            '[verification]\n'
            'inputs = ["candidate.txt", "accept.py"]\n'
            '[[verification.checks]]\n'
            'name = "acceptance"\n'
            'argv = ["{python}", "accept.py"]\n',
            encoding="utf-8",
        )
        self.command = ["workflow", "--workspace", str(self.root), "--config", str(config)]

    def workflow(self, worker_replies, *, writable=False):
        king = MockProvider(["DONE\nEverything passed."])
        worker = MockProvider(worker_replies)
        options = ["--allow-writes"] if writable else []
        with (
            patch("lst_kit.team.build_provider", side_effect=[worker, king]),
            patch.dict(os.environ, {"LST_KIT_TEST_PRIVATE": "synthetic credential"}),
            redirect_stdout(StringIO()) as output,
        ):
            code = main([
                *self.command, "Make candidate ready", "--verify", "--worker", "editor", "--text-tools", *options,
            ])
        return code, output.getvalue(), worker

    def checkpoints(self):
        return [
            json.loads(path.read_text(encoding="utf-8"))
            for path in (self.root / ".lst-kit" / "runs").glob("*.json")
        ]

    def test_done_cannot_skip_failing_check(self):
        code, output, worker = self.workflow([])
        self.assertEqual(code, 1, output)
        self.assertIn("acceptance failed (exit 1)", output)
        self.assertNotIn("Everything passed.", output)
        self.assertEqual(len(worker.calls), 0)
        self.assertEqual(self.checkpoints()[0]["status"], "failed")

    def test_failed_repair_stops_after_one_attempt(self):
        code, output, worker = self.workflow(["FINAL\nEverything passed."], writable=True)
        self.assertEqual(code, 1, output)
        self.assertNotIn("Everything passed.", output)
        self.assertEqual(len(worker.calls), 1)
        checkpoint = self.checkpoints()[0]
        self.assertTrue(checkpoint["repair_attempted"])
        self.assertEqual([attempt["status"] for attempt in checkpoint["attempts"]], ["failed", "failed"])

    def test_verified_repair_checks_new_snapshot_and_resume_rechecks(self):
        code, output, worker = self.workflow([
            'TOOL write_file\nARGS {"path": "candidate.txt", "content": "ready"}',
            "FINAL\nSet the candidate to ready.",
        ], writable=True)
        self.assertEqual(code, 0, output)
        self.assertIn("stop: verified", output)
        self.assertIn("acceptance passed (exit 0)", output)
        self.assertIn("expected ready candidate", worker.calls[0]["messages"][-1].content)
        original = self.checkpoints()[0]
        initial, repaired = original["attempts"]
        self.assertEqual((initial["status"], repaired["status"]), ("failed", "verified"))
        self.assertNotEqual(initial["revision"], repaired["revision"])
        self.assertFalse((self.root / "check-only.txt").exists())

        self.candidate.write_text("broken", encoding="utf-8")
        with patch("lst_kit.team.build_provider", side_effect=AssertionError("Resume called a model")), redirect_stdout(
            StringIO(),
        ) as resumed:
            code = main([*self.command, "--resume", original["run_id"]])
        self.assertEqual(code, 1, resumed.getvalue())
        self.assertIn("inputs changed since the saved run", resumed.getvalue())
        resumed_record = next(item for item in self.checkpoints() if item["resumed_from"] is not None)
        self.assertEqual(resumed_record["resumed_from"], original["run_id"])
        self.assertEqual(resumed_record["status"], "failed")

    def test_checks_get_independent_copies_and_workspace_drift_blocks_success(self):
        spec = VerificationSpec(("candidate.txt",), (
            Check("mutate_copy", ("{python}", "-c", "from pathlib import Path; Path('candidate.txt').write_text('changed')")),
            Check("inspect_copy", ("{python}", "-c", "from pathlib import Path; assert Path('candidate.txt').read_text() == 'broken'")),
        ))
        verifier = Verifier(self.root, spec, "0123456789ab", "Check snapshots")
        self.assertEqual(verifier.check().status, "verified")
        self.assertEqual(self.candidate.read_text(encoding="utf-8"), "broken")

        def edit_during_check(*args, **kwargs):
            self.candidate.write_text("new revision", encoding="utf-8")
            return subprocess.CompletedProcess(args[0], 0)

        with patch("lst_kit.verification.subprocess.run", side_effect=edit_during_check):
            report = verifier.check()
        self.assertEqual(report.status, "blocked")
        self.assertIn("inputs changed", report.problem)

    def test_docker_checks_require_the_configured_isolation(self):
        spec = VerificationSpec(("candidate.txt",), (
            Check("acceptance", ("{python}", "-c", "pass")),
        ), docker_image="python:3.12")

        def run(argv, **options):
            self.assertIn("--network=none", argv)
            self.assertIn("--pull=never", argv)
            self.assertIn("--entrypoint=python", argv)
            self.assertIn(f"source={options['cwd']}", argv[argv.index("--mount") + 1])
            self.assertNotEqual(options["cwd"], self.root)
            self.assertNotIn("LST_KIT_TEST_PRIVATE", options["env"])
            options["stdout"].write(b"Docker daemon unavailable")
            return subprocess.CompletedProcess(argv, 125)

        with (
            patch.dict(os.environ, {"LST_KIT_TEST_PRIVATE": "synthetic credential"}),
            patch("lst_kit.verification.shutil.which", return_value="docker"),
            patch("lst_kit.verification.subprocess.run", side_effect=run) as command,
        ):
            report = Verifier(self.root, spec, "0123456789ab", "Check isolation").check()
        self.assertEqual(command.call_count, 1)
        self.assertEqual(report.status, "blocked")
        self.assertIn("Docker daemon unavailable", report.render())
