"""Home win probability for game states built by features.game_states().

Averages a set of LightGBM models. With no trained models it falls back to a
Brownian-motion formula.
"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .features import NAMES
from .strength import Strength

PRIOR_Z = NAMES.index("prior_z")
MARGIN = NAMES.index("margin")
SECONDS_LEFT = NAMES.index("seconds_left")
OVERTIME = NAMES.index("overtime")


class Model:
    def __init__(self, boosters: list | None = None, slope: float = 1.6,
                 team_ratings: dict[str, float] | None = None):
        self.boosters = boosters or []
        # Log-odds per unit of prior_z; the trees correct this starting point.
        self.slope = slope
        self.strength = Strength(team_ratings)

    @classmethod
    def load(cls, folder: str | Path) -> "Model":
        info = Path(folder) / "model.json"
        if not info.exists():
            return cls()
        data = json.loads(info.read_text())
        return cls([lgb.Booster(model_file=str(Path(folder) / name))
                    for name in data["files"]],
                   data["slope"], data["team_ratings"])

    def predict(self, states: list | np.ndarray) -> np.ndarray:
        x = np.asarray(states, dtype=float)
        base = self.slope * x[:, PRIOR_Z]
        raw = [base + b.predict(x, raw_score=True) for b in self.boosters] or [base]
        p = np.mean([1 / (1 + np.exp(-np.clip(r, -35, 35))) for r in raw], axis=0)
        return p
