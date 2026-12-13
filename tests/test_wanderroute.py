"""Tests for CWVE equations, budget calibration, streaming routing, and CLI."""

import contextlib
import io
import json
import math
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace as NS
import unittest

from wanderroute import CWVE, Calibration, DetectorConfig, GenerationConfig, calibrate
from wanderroute.cli import main
from wanderroute.detector import score_trajectory
from wanderroute.routing import route, stream_small


def reference(logprobs, config):
    """Compute CWVE directly from sequence slices and sums."""
    variations, scores, result = [], [0.0], []
    for i in range(1, len(logprobs)):
        variation = sum(abs(logprobs[j] - logprobs[j - 1])
                        for j in range(max(1, i - config.w + 1), i + 1))
        past = variations[max(0, len(variations) - config.m):]
        baseline = sum(past) / len(past) if past else variation
        excess = variation - baseline - config.kappa
        score = max(0.0, scores[-1] + excess)
        result.append((variation, baseline, excess, score))
        variations.append(variation)
        scores.append(score)
    return result


def chunk(text="", lps=(), finish=None, thought=""):
    return NS(choices=[NS(delta=NS(content=text, reasoning_content=thought),
                          logprobs=NS(content=[NS(logprob=lp) for lp in lps]),
                          finish_reason=finish)])


class FakeStream:
    def __init__(self, events):
        self.events = events
        self.closed = False
        self.read = 0

    def __iter__(self):
        for event in self.events:
            self.read += 1
            if isinstance(event, Exception):
                raise event
            yield event

    def close(self):
        self.closed = True


class FakeClient:
    def __init__(self, response):
        self.response = response
        self.calls = []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class DetectorTests(unittest.TestCase):
    def test_each_step_matches_cwve_equations(self):
        rng = random.Random(17)
        for w, c, kappa in ((1, 1, 0), (2, 3, .1), (32, 3, .1), (64, 2, .5)):
            config = DetectorConfig(w, c, kappa)
            lps = [-rng.expovariate(2) for _ in range(1500)]
            detector = CWVE(config)
            self.assertEqual(detector.update(lps[0]).score, 0)
            for lp, expected in zip(lps[1:], reference(lps, config)):
                step = detector.update(lp)
                for actual, target in zip((step.variation, step.baseline,
                                           step.excess, step.score), expected):
                    self.assertAlmostEqual(actual, target, places=8)
            self.assertLessEqual(len(detector._deltas), w)
            self.assertLessEqual(len(detector._windows), w * c)

    def test_partial_history_and_additive_slack(self):
        detector = CWVE(DetectorConfig(2, 3, .1), threshold=.9)
        detector.update(-1)
        second = detector.update(-2)
        self.assertEqual(second.baseline, second.variation)
        self.assertEqual(second.score, 0)
        third = detector.update(-3)
        self.assertAlmostEqual(third.score, .9)
        self.assertTrue(third.crossed)  # Route when the score equals the threshold.
        self.assertEqual(detector.first_crossing, 3)

    def test_reset_and_first_crossing_latch(self):
        detector = CWVE(DetectorConfig(1, 1, .1), .5)
        for lp in [-1, -1, -3, -3, -3, -5]:
            detector.update(lp)
        self.assertEqual(detector.first_crossing, 3)
        self.assertGreater(detector.score, 0)
        detector.update(-5)
        self.assertEqual(detector.score, 0)

    def test_empty_single_and_constant_scores(self):
        for lps in ([], [-1], [-1] * 10000):
            self.assertEqual(score_trajectory(lps), 0)

    def test_invalid_values(self):
        for value in (math.nan, math.inf, -math.inf, .1):
            with self.assertRaises(ValueError):
                CWVE().update(value)
        for threshold in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                CWVE(threshold=threshold)
        for kwargs in ({"w": 0}, {"c": -1}, {"w": 2.5}, {"c": True},
                       {"kappa": -.1}, {"kappa": math.nan}):
            with self.assertRaises(ValueError):
                DetectorConfig(**kwargs)


class CalibrationTests(unittest.TestCase):
    config = DetectorConfig(1, 1, 0)

    def test_cutoff_agrees_with_online_crossings(self):
        traces = [[-1, -1, -float(i + 1), -1] for i in range(1, 11)]
        fitted = calibrate(traces, .3, self.config)
        decisions = []
        for lps in traces:
            detector = CWVE(self.config, fitted.threshold)
            for lp in lps:
                detector.update(lp)
            decisions.append(detector.first_crossing is not None)
        self.assertEqual(sum(decisions), 3)
        self.assertEqual(fitted.development_route_rate, .3)
        self.assertEqual(Calibration.from_dict(fitted.to_dict()), fitted)

    def test_ties_stay_together_and_prefer_lower_rate(self):
        traces = [[-1, -1, -3]] * 5
        fitted = calibrate(traces, .5, self.config)
        self.assertEqual(fitted.development_route_rate, 0)
        fitted = calibrate(traces, .8, self.config)
        self.assertEqual(fitted.development_route_rate, 1)

    def test_midpoint_rounding_prefers_lower_count(self):
        traces = [[-1, -1, -float(i + 2)] for i in range(5)]
        fitted = calibrate(traces, .3, self.config)
        self.assertEqual(fitted.development_route_rate, .2)

    def test_zero_scores_and_zero_target(self):
        fitted = calibrate([[-1] * 20] * 3, 1)
        self.assertEqual(fitted.development_route_rate, 0)
        self.assertGreater(fitted.threshold, 0)
        fitted = calibrate([[-1, -1, -10]], 0, self.config)
        self.assertGreater(fitted.threshold, 9)

    def test_invalid_development_data_and_method(self):
        for traces in ([], [[]]):
            with self.assertRaises(ValueError):
                calibrate(traces)
        for target in (-.1, 1.1, math.nan):
            with self.assertRaises(ValueError):
                calibrate([[-1]], target)
        value = calibrate([[-1]]).to_dict()
        value["method"] = "unsupported-method"
        with self.assertRaises(ValueError):
            Calibration.from_dict(value)


class RoutingTests(unittest.TestCase):
    calibration = Calibration(DetectorConfig(1, 1, 0), 1, .3, .3, 10)
    messages = [{"role": "user", "content": "original problem"}]

    def test_first_crossing_inside_multi_token_chunk_and_full_resolve(self):
        stream = FakeStream([chunk("discarded prefix", [-1, -1, -3, -9]),
                             chunk("must not be read", [-9], "stop")])
        small = FakeClient(stream)
        large = FakeClient(NS(choices=[NS(message=NS(content="large answer"),
                                          finish_reason="stop")],
                              usage=NS(completion_tokens=8)))
        result = route(small, large, "small", "large", self.messages, self.calibration)
        self.assertTrue(stream.closed)
        self.assertEqual(stream.read, 1)
        self.assertTrue(result["routed"])
        self.assertEqual(result["trigger_token"], 3)
        self.assertEqual(result["small_tokens_observed"], 3)
        self.assertEqual(result["answer"], "large answer")
        self.assertEqual(result["large_tokens"], 8)
        self.assertEqual(large.calls[0]["messages"], self.messages)
        self.assertEqual(small.calls[0]["logprobs"], True)
        self.assertNotIn("logprobs", large.calls[0])

    def test_keep_small_usage_chunks_and_reasoning(self):
        stream = FakeStream([NS(choices=[]), chunk(), chunk(thought="thinking", lps=[-1]),
                             chunk("small answer", [-1]), chunk(finish="stop")])
        large = FakeClient(None)
        result = route(FakeClient(stream), large, "small", "large",
                       self.messages, self.calibration)
        self.assertTrue(stream.closed)
        self.assertFalse(result["routed"])
        self.assertEqual(result["answer"], "small answer")
        self.assertEqual(result["reasoning"], "thinking")
        self.assertEqual(large.calls, [])

    def test_missing_logprobs_and_interrupted_stream_close_and_raise(self):
        cases = [([chunk("unobserved text")], ValueError),
                 ([chunk(thought="unobserved thinking")], ValueError),
                 ([chunk(finish="stop")], ValueError),
                 ([chunk("unfinished", [-1])], RuntimeError),
                 ([RuntimeError("connection lost")], RuntimeError)]
        for events, error in cases:
            stream = FakeStream(events)
            with self.assertRaises(error):
                stream_small(FakeClient(stream), "small", self.messages,
                             CWVE(), GenerationConfig())
            self.assertTrue(stream.closed)

    def test_collection_and_length_cap(self):
        stream = FakeStream([chunk("answer", [-1, -2, -3], "length")])
        result = stream_small(FakeClient(stream), "small", self.messages,
                              CWVE(), GenerationConfig(), collect=True)
        self.assertEqual(result["logprobs"], [-1, -2, -3])
        self.assertTrue(result["truncated"])
        self.assertEqual(result["small_tokens_observed"], 3)

    def test_generation_validation_and_optional_thinking(self):
        self.assertNotIn("extra_body", GenerationConfig(thinking=None).kwargs())
        for kwargs in ({"max_tokens": 0}, {"top_p": 0}, {"temperature": -1}):
            with self.assertRaises(ValueError):
                GenerationConfig(**kwargs)


class CLITests(unittest.TestCase):
    def test_calibrate_and_replay_with_frozen_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dev, test, artifact, predictions = [root / name for name in
                                                ("dev.jsonl", "test.jsonl", "h.json", "out.jsonl")]
            dev.write_text('\n'.join(json.dumps({"logprobs": [-1, -1, -i - 2],
                                                  "correct": False}) for i in range(10)))
            test.write_text(json.dumps({"id": "low", "logprobs": [-1] * 20}) + '\n' +
                            json.dumps({"id": "high", "logprobs": [-1, -1, -100]}))
            with contextlib.redirect_stdout(io.StringIO()):
                main(["calibrate", "--data", str(dev), "--out", str(artifact),
                      "--w", "1", "--c", "1", "--kappa", "0"])
                frozen = artifact.read_text()
                main(["replay", "--data", str(test), "--calibration", str(artifact),
                      "--out", str(predictions)])
            rows = [json.loads(line) for line in predictions.read_text().splitlines()]
            self.assertFalse(rows[0]["routed"])
            self.assertEqual(rows[1]["trigger_token"], 3)
            self.assertEqual(artifact.read_text(), frozen)
            with self.assertRaises(FileExistsError), contextlib.redirect_stdout(io.StringIO()):
                main(["replay", "--data", str(test), "--calibration", str(artifact),
                      "--out", str(predictions)])


if __name__ == "__main__":
    unittest.main()
