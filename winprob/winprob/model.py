"""Home win probability for game states built by features.game_states().

An average of LightGBM models, each a set of small corrections to a
random-walk formula. With no trained models, the formula alone is used.
"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .deep import DeepModel
from .features import AT, flip
from .lineups import Team
from .matchup import Matchup
from .strength import Strength


def sigmoid(raw):
    return 1 / (1 + np.exp(-np.clip(raw, -35, 35)))


class Model:
    def __init__(self, boosters: list | None = None, slope: float = 1.4):
        self.boosters = boosters or []
        self.slope = slope  # log-odds per unit of prior_z

    def _one_way(self, x: np.ndarray) -> np.ndarray:
        base = self.slope * x[:, AT["prior_z"]]
        if not self.boosters:
            return sigmoid(base)
        # New inputs go at the end, so a model trained before them still works.
        return np.mean([sigmoid(base + b.predict(x[:, :b.num_feature()], raw_score=True))
                        for b in self.boosters], axis=0)

    def predict(self, states: list | np.ndarray) -> np.ndarray:
        """Average of the view from each bench, so swapping the teams always
        gives exactly the opposite answer."""
        x = np.asarray(states, dtype=float)
        return (self._one_way(x) + 1 - self._one_way(flip(x))) / 2


class Bundle:
    """Everything the live service needs."""

    def __init__(self, model=None, strength=None, matchup=None, teams=None, info=None,
                 deep=None):
        self.model: Model = model or Model()
        self.strength: Strength = strength or Strength()
        self.matchup: Matchup = matchup or Matchup()
        self.teams: dict[str, Team] = teams or {}  # this season's player usage
        self.info: dict = info or {}
        self.deep: DeepModel | None = deep  # the second, better win model

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("lgbm-*.txt"):
            old.unlink()
        for i, booster in enumerate(self.model.boosters):
            booster.save_model(str(folder / f"lgbm-{i}.txt"))
        (folder / "model.json").write_text(json.dumps({
            **self.info, "slope": self.model.slope}, indent=1))
        (folder / "teams.json").write_text(json.dumps({
            "strength": self.strength.to_dict(), "matchup": self.matchup.to_dict(),
            "players": {t: team.to_list() for t, team in sorted(self.teams.items())},
        }))

    @classmethod
    def load(cls, folder: str | Path) -> "Bundle":
        folder = Path(folder)
        if not (folder / "model.json").exists():
            return cls()
        info = json.loads((folder / "model.json").read_text())
        teams = json.loads((folder / "teams.json").read_text())
        boosters = [lgb.Booster(model_file=str(p))
                    for p in sorted(folder.glob("lgbm-*.txt"))]
        return cls(Model(boosters, info["slope"]),
                   Strength.from_dict(teams["strength"]), Matchup.from_dict(teams["matchup"]),
                   {t: Team.from_list(v) for t, v in teams["players"].items()}, info,
                   DeepModel.load(folder / "deep"))
