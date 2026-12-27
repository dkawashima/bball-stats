"""Home-team win probability from score, clock and expected margin.

With no trained model file, falls back to a Brownian-motion prior: the final
margin is normal around (current margin + expected margin over the time left).
"""
import json
import math
from pathlib import Path

from .ratings import HOME_EDGE, MARGIN_SD
from .strength import Strength

REGULATION = 40 * 60


def features(margin: float, seconds_left: float,
             expected: float = HOME_EDGE) -> list[float]:
    """expected is the pregame home margin."""
    frac = max(seconds_left, 1.0) / REGULATION
    root = math.sqrt(frac)
    return [1.0, margin / root, expected * root]


class Model:
    def __init__(self, weights: list[float] | None = None,
                 team_ratings: dict[str, float] | None = None):
        self.weights = weights
        self.strength = Strength(team_ratings)

    @classmethod
    def load(cls, path: str | None) -> "Model":
        if path and Path(path).exists():
            data = json.loads(Path(path).read_text())
            return cls(data["weights"], data.get("team_ratings"))
        return cls()

    def predict(self, margin: float, seconds_left: float,
                final: bool = False, expected: float = HOME_EDGE) -> float:
        if final:
            return 1.0 if margin > 0 else 0.0
        x = features(margin, seconds_left, expected)
        if self.weights is None:
            z = (x[1] + x[2]) / MARGIN_SD
            return 0.5 * (1 + math.erf(z / math.sqrt(2)))
        z = sum(w * v for w, v in zip(self.weights, x))
        return 1 / (1 + math.exp(-max(-35.0, min(35.0, z))))
