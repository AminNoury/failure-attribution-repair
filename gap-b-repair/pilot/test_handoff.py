"""python test_handoff.py   (no API, no extra packages)"""
import tempfile
import unittest
from pathlib import Path

import handoff as h


class HandoffTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "calls.jsonl"

    def tearDown(self):
        self.dir.cleanup()

    def tape(self, fn=h.mock_model):
        return h.Tape(self.path, fn, "mock")

    def test_mock_solves_only_when_guided(self):
        rows = [r for i in range(20) for r in h.run_task(self.tape(), i, 1)]
        for r in rows:
            self.assertEqual(r["success"], r["condition"] == "guided", r)

    def test_rerun_uses_saved_calls_only(self):
        first = h.run_task(self.tape(), 0, 2)

        def forbidden(*_):
            raise AssertionError("model called during replay")

        self.assertEqual(h.run_task(self.tape(forbidden), 0, 2), first)

    def test_interrupted_run_resumes(self):
        calls = []

        def flaky(*args):
            calls.append(1)
            if len(calls) == 7:
                raise ConnectionError
            return h.mock_model(*args)

        with self.assertRaises(ConnectionError):
            h.run_task(self.tape(flaky), 0, 1)
        h.run_task(self.tape(flaky), 0, 1)
        self.assertEqual(len(calls), len(self.path.read_text().splitlines()) + 1)

    def test_changed_prompt_is_rejected(self):
        h.run_task(self.tape(), 0, 1)
        old, h.SYSTEM = h.SYSTEM, "changed"
        try:
            with self.assertRaises(RuntimeError):
                h.run_task(self.tape(), 0, 1)
        finally:
            h.SYSTEM = old

    def test_arms_differ_only_by_review_author(self):
        h.run_task(self.tape(), 0, 1)
        saved = self.tape().saved
        a = saved["task0/self/control/r0/t0"]["request"]
        b = saved["task0/handoff/control/r0/t0"]["request"]
        flat = lambda q: [p["text"].replace("[B] ", "") for c in q["contents"] for p in c["parts"]]
        self.assertEqual(flat(a), flat(b))  # same text, same order
        self.assertEqual(a["contents"][-1]["role"], "user")
        self.assertEqual(b["contents"][-1]["role"], "user")

    def test_only_review_uses_minimal_thinking(self):
        task = h.make_task(0)
        level = lambda i: h.build_request(task, "A", [], i)["generationConfig"]["thinkingConfig"]["thinkingLevel"]
        self.assertEqual((level(h.DO_STEP), level(h.REVIEW)), ("MEDIUM", "MINIMAL"))

    def test_leak_detector(self):
        task = h.make_task(0)
        self.assertFalse(h.leaks_value(task, "REVIEW: step 2 looks wrong."))
        self.assertTrue(h.leaks_value(task, f"REVIEW: it should be {task['values'][1]}."))


if __name__ == "__main__":
    unittest.main()
