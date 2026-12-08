import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ExampleTests(unittest.TestCase):
    def test_mock_orchestrator(self):
        proc = subprocess.run(
            [sys.executable, "examples/orchestrator_ollama.py", "--mock"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("stop: done", proc.stdout)
        self.assertIn("collectCoin", proc.stdout)
        self.assertIn("designer -> scripter", proc.stdout)
        self.assertNotIn("(saved 0)", proc.stdout)
        self.assertIn("saved", proc.stdout)
        self.assertIn("llama3.2", proc.stdout)


if __name__ == "__main__":
    unittest.main()
