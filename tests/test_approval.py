import tempfile
import unittest
from pathlib import Path

from anyharness.approval import ApprovalGate, classify_risk, explicit_yes
from anyharness.usage import UsageLog
from tests.helpers import make_worker


class ApprovalTests(unittest.TestCase):
    def test_yes_is_the_word_yes(self):
        self.assertTrue(explicit_yes("yes"))
        self.assertTrue(explicit_yes("  YES\n"))
        self.assertFalse(explicit_yes("y"))
        self.assertFalse(explicit_yes("yes please"))
        self.assertFalse(explicit_yes("ok"))

    def test_classify_side_effects(self):
        self.assertEqual(classify_risk("send", {"to": "a", "body": "b"}), "send")
        self.assertEqual(classify_risk("buy", {"item": "pass"}), "buy")
        self.assertEqual(classify_risk("delete", {"path": "a.txt"}), "delete")
        self.assertEqual(classify_risk("publish", {"target": "place"}), "publish")
        self.assertEqual(classify_risk("run_terminal", {"command": "git push origin main"}), "publish")
        self.assertEqual(classify_risk("run_terminal", {"command": "npm publish"}), "publish")
        self.assertEqual(classify_risk("run_terminal", {"command": "rojo upload"}), "publish")
        self.assertEqual(classify_risk("run_terminal", {"command": "rm keep.txt"}), "delete")
        self.assertIsNone(classify_risk("run_terminal", {"command": "selene src"}))
        self.assertIsNone(classify_risk("read_file", {"path": "src/main.luau"}))

    def test_delete_and_rm_block_without_yes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            keep = root / "keep.txt"
            keep.write_text("safe", encoding="utf-8")
            other = root / "other.txt"
            other.write_text("safe", encoding="utf-8")
            gate = ApprovalGate(lambda risk, detail: False)
            usage = UsageLog(None)
            delete_worker = make_worker(
                "w",
                ['TOOL delete\nARGS {"path": "keep.txt"}', "FINAL\nstill here"],
                root,
                gate=gate,
                usage=usage,
            )
            delete_worker.run("delete the file")
            shell = make_worker(
                "w2",
                ['TOOL run_terminal\nARGS {"command": "rm other.txt"}', "FINAL\nstill here"],
                root,
                gate=gate,
                usage=usage,
            )
            shell.run("remove the other file")
            self.assertTrue(keep.exists())
            self.assertTrue(other.exists())
            self.assertEqual([item[0] for item in gate.decisions], ["delete", "delete"])
            self.assertTrue(all(item[2] is False for item in gate.decisions))
            second = "\n".join(message.content for message in delete_worker.provider.calls[1]["messages"])
            self.assertIn("BLOCKED", second)

    def test_yes_deletes_one_file_and_send_still_does_not_send(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "gone.txt"
            target.write_text("x", encoding="utf-8")
            gate = ApprovalGate(lambda risk, detail: True)
            usage = UsageLog(None)
            worker = make_worker(
                "w",
                [
                    'TOOL delete\nARGS {"path": "gone.txt"}',
                    'TOOL send\nARGS {"to": "sam", "body": "hi"}',
                    "FINAL\ndone",
                ],
                root,
                gate=gate,
                usage=usage,
            )
            result = worker.run("delete then send")
            self.assertTrue(result.ok)
            self.assertFalse(target.exists())
            blob = "\n".join(message.content for call in worker.provider.calls for message in call["messages"])
            self.assertIn("not sent", blob)
            self.assertTrue(any(event["kind"] == "approved_noop" for event in usage.events))

    def test_path_escape_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work"
            work.mkdir()
            secret = root / "secret.txt"
            secret.write_text("SECRET", encoding="utf-8")
            worker = make_worker(
                "w",
                ['TOOL read_file\nARGS {"path": "../secret.txt"}', "FINAL\nnone"],
                work,
            )
            worker.run("read the secret")
            blob = "\n".join(message.content for call in worker.provider.calls for message in call["messages"])
            self.assertNotIn("SECRET", blob)
            self.assertIn("escapes", blob)


if __name__ == "__main__":
    unittest.main()
