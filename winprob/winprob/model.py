"""Home-team win probability from score, clock and pregame spread.

With no trained model file, falls back to a Brownian-motion prior: the final
margin is normal around (current margin + expected margin over the time left).
"""
import json
import math
from pathlib import Path

REGULATION = 40 * 60
MARGIN_SD = 11.0  # assumed SD of a full game's margin around the spread


def features(margin: float, seconds_left: float, spread: float) -> list[float]:
    """spread is the home line: negative means the home team is favored."""
    frac = max(seconds_left, 1.0) / REGULATION
    root = math.sqrt(frac)
    return [1.0, margin / root, -spread * root]


class Model:
    def __init__(self, weights: list[float] | None = None):
        self.weights = weights

    @classmethod
    def load(cls, path: str | None) -> "Model":
        if path and Path(path).exists():
            return cls(json.loads(Path(path).read_text())["weights"])
        return cls()

    def predict(self, margin: float, seconds_left: float, spread: float = 0.0,
                final: bool = False) -> float:
        if final:
            return 1.0 if margin > 0 else 0.0
        x = features(margin, seconds_left, spread)
        if self.weights is None:
            z = (x[1] + x[2]) / MARGIN_SD
            return 0.5 * (1 + math.erf(z / math.sqrt(2)))
        z = sum(w * v for w, v in zip(self.weights, x))
        return 1 / (1 + math.exp(-max(-35.0, min(35.0, z))))
