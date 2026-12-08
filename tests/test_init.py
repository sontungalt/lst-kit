import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from lst_kit.cli import main


class InitTests(unittest.TestCase):
    def test_init_writes_once_and_names_the_next_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = StringIO()
            with redirect_stdout(out):
                code = main(["init", "--dir", tmp])
            self.assertEqual(code, 0)
            config = (root / "lst-kit.toml").read_text(encoding="utf-8")
            self.assertIn('model = "llama3.2"', config)
            self.assertTrue((root / "skills").is_dir())
            self.assertTrue((root / ".lst-kit").is_dir())
            text = out.getvalue()
            self.assertIn("wrote lst-kit.toml", text)
            self.assertIn("lst-kit run", text)
            (root / "lst-kit.toml").write_text(config + "\n# edited\n", encoding="utf-8")
            again = StringIO()
            with redirect_stdout(again):
                code = main(["init", "--dir", tmp])
            self.assertEqual(code, 0)
            self.assertIn("kept lst-kit.toml", again.getvalue())
            self.assertIn("# edited", (root / "lst-kit.toml").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
