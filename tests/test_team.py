import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from lst_kit.cli import main
from lst_kit.orchestrator import Orchestrator
from lst_kit.provider import MockProvider
from tests.helpers import make_worker


class TeamTests(unittest.TestCase):
    def test_workflow_delegates_to_named_workers_with_less_input_in_lean_mode(self):
        totals = []
        with tempfile.TemporaryDirectory() as tmp:
            for extra in (["--full-context"], []):
                work = Path(tmp) / str(len(totals))
                with redirect_stdout(StringIO()) as output:
                    code = main([
                        "workflow", "Summarize a proposal", "--worker", "analyst", "--worker", "editor",
                        "--mock", "--trace", "--workspace", str(work), *extra,
                    ])
                self.assertEqual(code, 0, output.getvalue())
                self.assertIn("orchestrator -> analyst", output.getvalue())
                self.assertIn("orchestrator -> editor", output.getvalue())
                self.assertIn("(estimated)", output.getvalue())
                log = work / ".lst-kit" / "usage.jsonl"
                calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
                agents = [call["agent"] for call in calls if call["kind"] == "completion"]
                self.assertEqual((agents[0], agents[-1]), ("orchestrator", "orchestrator"))
                self.assertCountEqual(agents[1:-1], ["analyst", "editor"])
                totals.append((sum(call["input_tokens"] for call in calls), sum(call["output_tokens"] for call in calls)))
        self.assertLess(totals[1][0], totals[0][0])
        self.assertEqual(totals[1][1], totals[0][1])

    def test_always_allow_approves_each_workflow_hook_without_prompting(self):
        worker = MockProvider([
            'TOOL send\nARGS {"to": "fixture", "body": "Approved sample"}',
            'TOOL publish\nARGS {"target": "fixture"}',
            "FINAL\nBoth hooks approved.",
        ])
        king = MockProvider(["HANDOFF editor\nSTEP actions\nTASK\nCheck both hooks.", "DONE\nBoth hooks approved."])
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("lst_kit.team.build_provider", side_effect=[worker, king]),
            patch("builtins.input", side_effect=AssertionError("Unexpected interactive approval")),
            redirect_stdout(StringIO()) as output,
        ):
            code = main([
                "workflow", "Check both hooks", "--worker", "editor", "--workspace", tmp,
                "--allow-writes", "--always-allow", "--text-tools",
            ])
            log = Path(tmp, ".lst-kit", "usage.jsonl")
            events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(code, 0, output.getvalue())
        self.assertEqual([event["verb"] for event in events if event["kind"] == "approved_noop"], ["send", "publish"])
        self.assertIn("Both hooks approved.", output.getvalue())

    def test_batch_overlaps_workers_and_relays_results_in_one_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            analyst = make_worker("analyst", [
                'TOOL write_file\nARGS {"path": "blocked.txt", "content": "x"}', "FINAL\nAnalysis complete.",
            ], root)
            editor = make_worker("editor", ["FINAL\nReview complete."], root)
            simultaneous = Barrier(2, timeout=5)

            def synchronize_start(provider):
                original = provider.complete

                def complete(*args, **kwargs):
                    if not provider.calls:
                        simultaneous.wait()
                    return original(*args, **kwargs)

                return patch.object(provider, "complete", side_effect=complete)

            king = MockProvider([
                "BATCH\nHANDOFF analyst inspect\nInspect the inputs.\nHANDOFF editor review\nReview the output.",
                "DONE\nAnalysis and review complete.",
            ])
            with synchronize_start(analyst.provider), synchronize_start(editor.provider):
                result = Orchestrator(
                    king, {"analyst": analyst, "editor": editor}, planner_model="mock", jobs=2,
                ).run("Inspect inputs and outputs.")
            self.assertFalse((root / "blocked.txt").exists())
        self.assertTrue(result.ok)
        self.assertEqual(len(king.calls), 2)
        note = king.calls[-1]["messages"][-1].content
        self.assertLess(note.index("Analysis complete."), note.index("Review complete."))
        self.assertIn("BLOCKED: write_file", analyst.provider.calls[-1]["messages"][-1].content)

    def test_compact_relay_keeps_error_and_full_transcript(self):
        body = ("repeat this status line\n" * 30) + "error: input is missing"
        with tempfile.TemporaryDirectory() as tmp:
            worker = make_worker("analyst", ["FINAL\n" + body], Path(tmp))
            planner = MockProvider(["HANDOFF analyst\nSTEP inspect\nTASK\nInspect status", "DONE\nComplete"])
            result = Orchestrator(planner, {"analyst": worker}, planner_model="mock", compact_results=True).run("Check status")
        self.assertTrue(result.ok)
        relayed = planner.calls[1]["messages"][-1].content
        self.assertLess(len(relayed), len(body))
        self.assertIn("error: input is missing", relayed)
        self.assertEqual(next(entry.body for entry in result.transcript if entry.kind == "result"), body)
        self.assertGreater(result.usage.totals()["saved_chars"], 0)
