import unittest
from pathlib import Path

from anyharness.compress import compress_tool_output, estimate_tokens, trim_messages
from anyharness.types import Message

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "examples" / "fixtures" / "rojo-build.log"


class CompressTests(unittest.TestCase):
    def test_strips_ansi_and_collapses_repeats(self):
        text = "\x1b[31merror: boom\x1b[0m\n" + "\n".join(["waiting"] * 5)
        result = compress_tool_output(text)
        self.assertNotIn("\x1b", result.text)
        self.assertIn("error: boom", result.text)
        self.assertIn("waiting  (repeated 5 times)", result.text)
        self.assertGreater(result.saved_chars, 0)

    def test_sample_log_keeps_head_tail_and_errors(self):
        raw = LOG.read_text(encoding="utf-8")
        result = compress_tool_output(raw)
        self.assertNotIn("\x1b", result.text)
        self.assertIn("rojo 7.4.4", result.text)
        self.assertIn("repeated 8 times", result.text)
        self.assertIn("attempt to index nil", result.text)
        self.assertIn("stack traceback:", result.text)
        self.assertIn("build failed, exit code 1", result.text)
        self.assertNotIn("debug chunk 0070", result.text)
        self.assertIn("[omitted ", result.text)
        self.assertGreater(result.saved_chars, result.before_chars // 2)
        self.assertGreater(result.saved_tokens_estimate, 1000)

    def test_trim_summarizes_the_middle(self):
        filler = "x" * 2000
        messages = [Message("system", "SYSTEM RULES")]
        for index in range(10):
            messages.append(Message("user", f"note {index} " + filler))
        trimmed = trim_messages(messages, budget_tokens=3000)
        blob = "\n".join(message.content for message in trimmed)
        self.assertIn("SYSTEM RULES", blob)
        self.assertIn("[earlier context summarized]", blob)
        self.assertIn("note 9", trimmed[-1].content)
        self.assertEqual(sum(message.content.count(filler) for message in trimmed), 5)
        self.assertLess(estimate_tokens(trimmed), estimate_tokens(messages))
        self.assertLessEqual(estimate_tokens(trimmed), 3000)


if __name__ == "__main__":
    unittest.main()
