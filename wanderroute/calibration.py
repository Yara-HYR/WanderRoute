"""Label-free routing-budget calibration on development trajectories."""

from collections import Counter
from dataclasses import asdict, dataclass
import math
from itertools import chain
from typing import Iterable

from .detector import DetectorConfig, score_trajectory

METHOD = "cwve-additive-partial-history-v1"


@dataclass(frozen=True)
class Calibration:
    detector: DetectorConfig
    threshold: float
    target_route_rate: float
    development_route_rate: float
    development_size: int

    def to_dict(self) -> dict:
        return {"method": METHOD, **asdict(self)}

    @classmethod
    def from_dict(cls, value: dict) -> "Calibration":
        data = dict(value)
        if data.pop("method") != METHOD:
            raise ValueError("Calibration uses a different CWVE implementation")
        data["detector"] = DetectorConfig(**data["detector"])
        result = cls(**data)
        if not math.isfinite(result.threshold) or result.threshold <= 0:
            raise ValueError("Invalid calibrated threshold")
        return result


def calibrate(trajectories: Iterable[Iterable[float]], target: float = 0.30,
              config: DetectorConfig = DetectorConfig()) -> Calibration:
    """Choose the realizable development RR nearest target; ties prefer lower RR.

    A query routes iff S* >= h. Queries with identical scores share a routing
    decision. A positive threshold keeps zero-score trajectories on the small
    model. Calibration uses trajectory scores and the requested route rate.
    """
    if not math.isfinite(target) or not 0 <= target <= 1:
        raise ValueError("target must be in [0, 1]")
    scores = []
    for trajectory in trajectories:
        # Require at least one token observation per development trajectory.
        iterator = iter(trajectory)
        try:
            first = next(iterator)
        except StopIteration:
            raise ValueError("Development trajectories must contain logprobs") from None
        scores.append(score_trajectory(chain([first], iterator), config))
    if not scores:
        raise ValueError("Development set is empty")

    threshold = math.nextafter(max(scores), math.inf)
    if not math.isfinite(threshold):
        raise ValueError("Development scores exceed the supported numeric range")
    n = len(scores)
    best_rate = 0.0
    best_key = (target * n, 0)
    routed = 0
    for score, count in sorted(Counter(scores).items(), reverse=True):
        if score <= 0:
            break
        routed += count
        rate = routed / n
        key = (abs(routed - target * n), routed)
        if key < best_key:
            best_key, best_rate, threshold = key, rate, score
    return Calibration(config, threshold, target, best_rate, n)
