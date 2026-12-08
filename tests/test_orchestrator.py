import tempfile
import unittest
from pathlib import Path

from anyharness.orchestrator import (
    Done,
    Orchestrator,
    Policy,
    ProtocolError,
    StepRecord,
    classify_worker,
    parse_planner,
)
from anyharness.provider import MockProvider
from anyharness.usage import UsageLog
from tests.helpers import make_worker


def _orch(planner_replies, workers, usage=None):
    return Orchestrator(
        MockProvider(planner_replies),
        workers,
        planner_model="planner-model",
        usage=usage or UsageLog(None),
        temperature=0,
    )


class PolicyTests(unittest.TestCase):
    def test_two_exchanges_then_escalate(self):
        policy = Policy()
        step = StepRecord("topic")
        self.assertEqual(policy.admit_exchange(step), "deliver")
        self.assertEqual(policy.admit_exchange(step), "deliver")
        self.assertEqual(policy.admit_exchange(step), "escalate")
        self.assertEqual(step.exchanges, 2)
        other = StepRecord("other-topic")
        self.assertEqual(policy.admit_exchange(other), "deliver")

    def test_two_failures_then_stop(self):
        policy = Policy()
        step = StepRecord("build")
        self.assertEqual(policy.note_failure(step), "retry")
        self.assertEqual(policy.note_failure(step), "stop")
        self.assertEqual(policy.note_failure(StepRecord("other")), "retry")


class OrchestratorTests(unittest.TestCase):
    def test_exchange_cap_escalates_before_the_third_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            usage = UsageLog(None)
            designer = make_worker(
                "designer",
                [
                    "FINAL\nASK scripter: first question",
                    "FINAL\nASK scripter: third message should not send",
                ],
                root,
                model="big-model",
                usage=usage,
            )
            scripter = make_worker(
                "scripter",
                [
                    "FINAL\nASK designer: second message",
                    "FINAL\nshould not be called",
                ],
                root,
                model="small-model",
                usage=usage,
            )
            orch = _orch(
                [
                    "HANDOFF designer\nSTEP topic1\nTASK\nStart",
                    "DONE\nI will decide this myself.",
                ],
                {"designer": designer, "scripter": scripter},
                usage,
            )
            result = orch.run("make a coin")
            exchanges = orch.steps["topic1"].exchanges
        self.assertTrue(result.ok)
        self.assertEqual(result.stop_reason, "done")
        self.assertEqual(len(scripter.provider.calls), 1)
        self.assertEqual(len(designer.provider.calls), 2)
        self.assertEqual(designer.provider.calls[0]["model"], "big-model")
        self.assertEqual(scripter.provider.calls[0]["model"], "small-model")
        self.assertEqual(exchanges, 2)
        self.assertTrue(any(entry.kind == "escalate" for entry in result.transcript))
        self.assertNotIn("should not be called", result.text)
        joined = "\n".join(entry.body for entry in result.transcript)
        self.assertNotIn("should not be called", joined)

    def test_two_delivered_messages_can_still_finish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            designer = make_worker(
                "designer",
                [
                    "FINAL\nASK scripter: Name one function.",
                    "FINAL\nYellow coin. Function collectCoin.",
                ],
                root,
            )
            scripter = make_worker(
                "scripter",
                ["FINAL\nfunction collectCoin(player)"],
                root,
            )
            orch = _orch(
                [
                    "HANDOFF designer\nSTEP pickup\nTASK\nDesign it.",
                    "DONE\ncollectCoin on a yellow coin.",
                ],
                {"designer": designer, "scripter": scripter},
            )
            result = orch.run("coin")
        self.assertTrue(result.ok)
        self.assertEqual(orch.steps["pickup"].exchanges, 2)
        self.assertEqual(len(scripter.provider.calls), 1)
        self.assertEqual(len(designer.provider.calls), 2)
        self.assertIn("collectCoin", result.text)

    def test_two_failures_on_the_same_step_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            coder = make_worker(
                "coder",
                [
                    "FINAL\nFAIL: build broke",
                    "FINAL\nFAIL: build broke again",
                    "FINAL\nshould not run",
                ],
                root,
            )
            planner = MockProvider(
                [
                    "HANDOFF coder\nSTEP build\nTASK\nBuild it",
                    "HANDOFF coder\nSTEP build\nTASK\nRetry the build",
                    "DONE\nshould not get here",
                ]
            )
            result = Orchestrator(planner, {"coder": coder}, planner_model="p").run("ship")
        self.assertFalse(result.ok)
        self.assertEqual(result.stop_reason, "two_failures")
        self.assertEqual(len(coder.provider.calls), 2)
        self.assertEqual(len(planner.calls), 2)
        self.assertIn("build", result.text)
        self.assertNotIn("should not run", result.text)

    def test_failures_are_counted_per_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            coder = make_worker(
                "coder",
                [
                    "FINAL\nFAIL: step a broke",
                    "FINAL\nFAIL: step b broke",
                    "FINAL\nsuccess on the retry",
                ],
                root,
            )
            result = _orch(
                [
                    "HANDOFF coder\nSTEP a\nTASK\none",
                    "HANDOFF coder\nSTEP b\nTASK\ntwo",
                    "HANDOFF coder\nSTEP b\nTASK\nretry two",
                    "DONE\nok",
                ],
                {"coder": coder},
            ).run("work")
        self.assertTrue(result.ok)
        self.assertEqual(result.text, "ok")
        self.assertEqual(len(coder.provider.calls), 3)

    def test_planner_parse(self):
        done = parse_planner("just finish")
        self.assertIsInstance(done, Done)
        self.assertEqual(done.text, "just finish")
        with self.assertRaises(ProtocolError):
            parse_planner("HANDOFF coder\nnope")
        kind = classify_worker("ASK scripter: hello\nmore")
        self.assertEqual(kind.worker, "scripter")
        self.assertEqual(kind.text, "hello\nmore")


if __name__ == "__main__":
    unittest.main()
