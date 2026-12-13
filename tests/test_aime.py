"""AIME data validation, integer grading, experiment binding, and resume tests."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from wanderroute.aime import extract_answer, grade, load_data, main
from wanderroute.cli import main as generic_main


class AIMEDataTests(unittest.TestCase):
    def test_answer_extraction(self):
        examples = {
            r"The answer is \boxed{248}.": 248,
            r"\boxed{\text{007}}": 7,
            r"\boxed{\mathrm{248}}": 248,
            r"\boxed{100} then \boxed{248}": 248,
            "Reasoning mentions 999 and 123.\nFinal answer: $248$": 248,
            "<think>\\boxed{999}</think>\n248": 248,
            "<think>\\boxed{999}</think>\nNo answer": None,
            r"\boxed{1000}": None,
            r"\boxed{-1}": None,
            r"\boxed{248/1}": None,
            r"\boxed{248.0}": None,
            r"\boxed{248": None,
            "We tried 248 cases": None,
            "": None,
        }
        for text, expected in examples.items():
            with self.subTest(text=text):
                self.assertEqual(extract_answer(text), expected)

    def test_loading_local_field_formats_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "test.jsonl"
            prepared = Path(folder) / "prepared.jsonl"
            source.write_text(json.dumps({"problem": "problem one", "answer": "007"}) + "\n" +
                              json.dumps({"question": "problem two", "ground_truth": "248"}))
            items = load_data(source, 2025, True)
            self.assertEqual([row["answer"] for row in items], [7, 248])
            with contextlib.redirect_stdout(io.StringIO()):
                main(["prepare", "--source", str(source), "--year", "2025",
                      "--out", str(prepared), "--allow-subset"])
            self.assertEqual(load_data(prepared, 2025, True), items)
            with self.assertRaises(ValueError):
                load_data(source, 2025)
            with self.assertRaises(ValueError):
                load_data(prepared, 2024, True)

    def test_reject_duplicate_questions_and_bad_gold(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.jsonl"
            for rows in ([{"question": "one", "answer": 1}] * 2,
                         [{"question": "one", "answer": 1000}],
                         [{"question": "one", "answer": True}], []):
                path.write_text("\n".join(json.dumps(row) for row in rows))
                with self.assertRaises(ValueError):
                    load_data(path, 2025, True)

    def test_grading_joins_by_id_and_requires_full_coverage(self):
        items = [{"id": "a", "answer": 7}, {"id": "b", "answer": 248}]
        predictions = [{"id": "b", "answer": r"\boxed{248}", "routed": True},
                       {"id": "a", "answer": "No solution", "routed": False}]
        scored, report = grade(items, predictions)
        self.assertEqual(report["accuracy"], .5)
        self.assertEqual(report["route_rate"], .5)
        self.assertEqual(report["unparsed"], 1)
        self.assertEqual(scored[0]["id"], "a")
        for invalid in (predictions[:1], predictions + predictions):
            with self.assertRaises(ValueError):
                grade(items, invalid)

    def test_generic_replay_rejects_empty_trace(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dev, test, artifact, output = [root / name for name in
                                          ("dev.jsonl", "test.jsonl", "cal.json", "out.jsonl")]
            dev.write_text('{"logprobs":[-1,-1,-3]}')
            test.write_text('{"logprobs":[]}')
            with contextlib.redirect_stdout(io.StringIO()):
                generic_main(["calibrate", "--data", str(dev), "--out", str(artifact)])
                with self.assertRaises(ValueError):
                    generic_main(["replay", "--data", str(test), "--calibration", str(artifact),
                                  "--out", str(output)])


class MemoryStream:
    def __init__(self, answer, lps):
        self.closed = False
        self.event = NS(choices=[NS(delta=NS(content=answer), finish_reason="stop",
                                    logprobs=NS(content=[NS(logprob=lp) for lp in lps]))])

    def __iter__(self):
        yield self.event

    def close(self):
        self.closed = True


class ModelClient:
    def __init__(self, large=False):
        self.large = large
        self.calls = []
        self.streams = []
        self.fail_once = False
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        question = kwargs["messages"][-1]["content"]
        self.calls.append(question)
        if self.fail_once and question == "test high":
            self.fail_once = False
            raise RuntimeError("temporary request failure")
        lps = {"dev low": [-1, -1, -1], "dev medium": [-1, -1, -3],
               "dev high": [-1, -1, -5], "test low": [-1, -1, -1],
               "test high": [-1, -1, -11]}[question]
        answer = r"\boxed{248}" if question == "test high" else r"\boxed{7}"
        if kwargs.get("stream"):
            stream = MemoryStream(answer, lps)
            self.streams.append(stream)
            return stream
        return NS(choices=[NS(message=NS(content=answer), finish_reason="stop")],
                  usage=NS(completion_tokens=10 if self.large else 5))

    def close(self):
        pass


class AIMEExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        dev, test = self.root / "dev.jsonl", self.root / "test.jsonl"
        dev.write_text("\n".join(json.dumps({"question": "dev " + name, "answer": 7})
                                   for name in ("low", "medium", "high")))
        test.write_text("\n".join(json.dumps({"question": "test " + name, "answer": answer})
                                    for name, answer in (("low", 7), ("high", 248))))
        self.arguments = ["run", "--dev", str(dev), "--test", str(test),
                          "--out-dir", str(self.root / "output"),
                          "--small-url", "http://small/v1", "--large-url", "http://large/v1",
                          "--seeds", "0,1", "--allow-subset", "--target", ".34",
                          "--w", "1", "--c", "1", "--kappa", "0", "--baselines"]
        self.small, self.large = ModelClient(), ModelClient(large=True)

    def execute(self, arguments=None):
        with patch("wanderroute.aime.make_client", side_effect=[self.small, self.large]), \
                contextlib.redirect_stdout(io.StringIO()):
            main(arguments or self.arguments)

    def test_two_seed_workflow_baselines_and_cached_rerun(self):
        self.execute()
        summary = json.loads((self.root / "output" / "summary.json").read_text())
        self.assertEqual(summary["seeds"], [0, 1])
        self.assertEqual(summary["aggregate"]["route.accuracy"]["mean"], 1)
        self.assertEqual(summary["aggregate"]["route.route_rate"]["mean"], .5)
        self.assertAlmostEqual(summary["aggregate"]["route.rcc_proxy"]["mean"], 330.2 / 640)
        for seed in (0, 1):
            folder = self.root / "output" / f"seed_{seed}"
            calibration = json.loads((folder / "calibration.json").read_text())
            self.assertEqual(calibration["calibration"]["threshold"], 4)
            rows = [json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()]
            self.assertFalse(rows[0]["routed"])
            self.assertEqual(rows[1]["trigger_token"], 3)
        self.assertTrue(all(stream.closed for stream in self.small.streams))
        counts = (len(self.small.calls), len(self.large.calls))
        self.execute()
        self.assertEqual((len(self.small.calls), len(self.large.calls)), counts)

    def test_resume_after_request_failure(self):
        self.small.fail_once = True
        with self.assertRaises(RuntimeError):
            self.execute()
        dev_calls = sum(question.startswith("dev") for question in self.small.calls)
        self.execute()
        # Seed 0 development is reused; only seed 1 adds three development calls.
        self.assertEqual(sum(question.startswith("dev") for question in self.small.calls), dev_calls + 3)
        self.assertTrue((self.root / "output" / "summary.json").exists())

    def test_changed_generation_configuration_is_rejected(self):
        self.execute()
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            self.execute(self.arguments + ["--temperature", "1.0"])

    def test_development_test_overlap_is_rejected_before_requests(self):
        (self.root / "test.jsonl").write_text(json.dumps({"question": "dev low", "answer": 7}))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.execute()
        self.assertFalse(self.small.calls)


if __name__ == "__main__":
    unittest.main()
