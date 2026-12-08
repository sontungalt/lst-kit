import tempfile
import unittest
from pathlib import Path

from anyharness.provider import MockProvider
from anyharness.route import route_task
from tests.helpers import make_worker


class RouteTests(unittest.TestCase):
    def test_easy_and_hard(self):
        self.assertEqual(route_task("Summarize this error log"), "cheap")
        self.assertEqual(route_task("Classify this bug report"), "cheap")
        self.assertEqual(route_task("translate this sentence to French"), "cheap")
        self.assertEqual(route_task("Implement a Rojo combat loop"), "primary")
        self.assertEqual(route_task("Classify this and then implement the fix"), "primary")
        self.assertEqual(route_task("hello there"), "primary")
        self.assertEqual(route_task("Ask the designer"), "primary")

    def test_worker_sends_easy_work_to_the_cheap_model(self):
        cheap = MockProvider(["FINAL\nfrom cheap"])
        with tempfile.TemporaryDirectory() as tmp:
            worker = make_worker(
                "notes",
                ["FINAL\nfrom primary"],
                Path(tmp),
                model="big",
                cheap_provider=cheap,
                cheap_model="small",
            )
            easy = worker.run("Summarize this log in one line")
            hard = worker.run("Implement a Rojo project tree")
        self.assertEqual(easy.text, "from cheap")
        self.assertEqual(cheap.calls[0]["model"], "small")
        self.assertEqual(hard.text, "from primary")
        self.assertEqual(worker.provider.calls[0]["model"], "big")
        self.assertEqual(len(cheap.calls), 1)


if __name__ == "__main__":
    unittest.main()
