import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "try_memory.py"


class PreviewTests(unittest.TestCase):
    def test_missing_codex_explains_how_to_run_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--codex"], cwd=tmp, env=dict(os.environ, PATH=""),
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("Codex CLI", result.stderr)
            self.assertIn("without --codex", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_offline_demo_ignores_personal_config_and_credentials(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "lst-kit.toml").write_text("[broken", encoding="utf-8")
            env = dict(os.environ, LST_KIT_CONFIG=str(root / "missing.toml"), TEST_PASSWORD="a")
            result = subprocess.run(
                [sys.executable, "-I", "-S", str(SCRIPT)], cwd=root, env=env,
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stdout.count("PASS   "), 4)
            self.assertIn(".lst-kit/worktree.md", result.stdout)
            self.assertIn("--private", result.stdout)
            self.assertFalse((root / ".lst-kit").exists())
