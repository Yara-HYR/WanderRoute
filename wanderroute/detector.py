"""Causal CWVE with O(1) updates and O(w + m) detector memory."""

from collections import deque
from dataclasses import dataclass
import math
from typing import Iterable


@dataclass(frozen=True)
class DetectorConfig:
    w: int = 32
    c: int = 3
    kappa: float = 0.10

    def __post_init__(self):
        for name in ("w", "c"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(self.kappa) or self.kappa < 0:
            raise ValueError("kappa must be finite and nonnegative")

    @property
    def m(self) -> int:
        return self.c * self.w


@dataclass(frozen=True)
class Step:
    token: int  # One-based token position, including the initial token.
    variation: float
    baseline: float
    excess: float
    score: float
    peak: float
    crossed: bool


class CWVE:
    """Accumulate baseline-centered variation after each generated token.

    At t=2, mu_2 = V_2. Thereafter the baseline contains up to m *past*
    variation windows. Slack is additive: E_t = V_t - mu_t - kappa.
    A fresh instance is required for every independent trajectory.
    """

    def __init__(self, config: DetectorConfig = DetectorConfig(),
                 threshold: float | None = None):
        if threshold is not None and (not math.isfinite(threshold) or threshold <= 0):
            raise ValueError("threshold must be finite and positive, or None")
        self.config = config
        self.threshold = threshold
        self._deltas: deque[float] = deque()
        self._windows: deque[float] = deque()
        self._window_sum = 0.0
        self._baseline_sum = 0.0
        self._previous: float | None = None
        self.tokens = 0
        self.score = 0.0
        self.peak = 0.0
        self.first_crossing: int | None = None

    def update(self, logprob: float) -> Step:
        lp = float(logprob)
        if not math.isfinite(lp) or lp > 0:
            raise ValueError("Each token logprob must be finite and <= 0")
        self.tokens += 1
        if self._previous is None:
            self._previous = lp
            return Step(self.tokens, 0.0, 0.0, 0.0, 0.0, 0.0, False)

        delta = abs(lp - self._previous)
        self._previous = lp
        if len(self._deltas) == self.config.w:
            self._window_sum -= self._deltas.popleft()
        self._deltas.append(delta)
        self._window_sum += delta
        variation = self._window_sum
        baseline = (self._baseline_sum / len(self._windows)
                    if self._windows else variation)
        excess = variation - baseline - self.config.kappa
        self.score = max(0.0, self.score + excess)
        self.peak = max(self.peak, self.score)

        # Insert V_t only after evaluating the baseline mu_t.
        if len(self._windows) == self.config.m:
            self._baseline_sum -= self._windows.popleft()
        self._windows.append(variation)
        self._baseline_sum += variation
        crossed = self.threshold is not None and self.score >= self.threshold
        if crossed and self.first_crossing is None:
            self.first_crossing = self.tokens
        return Step(self.tokens, variation, baseline, excess,
                    self.score, self.peak, crossed)


def score_trajectory(logprobs: Iterable[float],
                     config: DetectorConfig = DetectorConfig()) -> float:
    """Return the maximum CWVE score over a token logprob sequence."""
    detector = CWVE(config)
    for lp in logprobs:
        detector.update(lp)
    return detector.peak
