"""Download seasons, train the LightGBM set, and test it on unseen seasons.

    python -m winprob.train --first 2021 --last 2025

A season is named by the year it starts in: 2025 is 2025-26. The score to
minimize is the Brier score: the mean squared error of the probability.
"""
import argparse
import json
from datetime import timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np

from . import ncaa
from .download import download, load_plays
from .features import MONOTONE, NAMES, decided, game_states
from .model import PRIOR_Z, SECONDS_LEFT, Model
from .ratings import Ratings
from .strength import Strength

PARAMS = {
    "objective": "binary", "metric": "None", "learning_rate": 0.03,
    "num_leaves": 15, "min_data_in_leaf": 2000, "lambda_l2": 10.0,
    "bagging_fraction": 0.5, "bagging_freq": 1, "feature_fraction": 0.8,
    "monotone_constraints": MONOTONE, "verbosity": -1,
}
FOLDS = 5
MAX_ROUNDS = 1500


def rate(games: list, k: float, carry: float) -> tuple[list[float], Strength]:
    """Each game's expected margin, using only results from before it."""
    strength, expected, current = Strength(k=k, carry=carry), [], None
    for season, _, g in games:
        if current is not None and season != current:
            strength.new_season()
        current = season
        expected.append(strength.expected(g.home, g.away))
        strength.update(g.home, g.away, g.home_score - g.away_score)
    return expected, strength


def tune_ratings(games: list, first: int, test: int) -> tuple[float, float]:
    """Pick rating settings by margin error, ignoring the test season on."""
    def error(setting):
        expected, _ = rate(games, *setting)
        return np.mean([(g.home_score - g.away_score - e) ** 2
                        for (s, _, g), e in zip(games, expected)
                        if first < s < test])
    return min(((k, c) for k in (0.05, 0.08, 0.12, 0.16, 0.2)
                for c in (0.5, 0.7, 0.85, 1.0)), key=error)


def game_rows(plays: list, game: ncaa.Game, expected: float) -> list[list[float]]:
    """Distinct undecided states of one game, or [] if the feed is incomplete."""
    scores = [p[2:4] for p in plays if min(p[2] or 0, p[3] or 0) >= 0]
    if not scores or tuple(scores[-1]) != (game.home_score, game.away_score):
        return []
    rows = []
    for i, state in game_states(plays, expected):
        if not decided(plays[i][0], state) and (not rows or rows[-1] != state):
            rows.append(state)
    return rows


class Data:
    """All plays, stacked, with the game and season each one came from."""

    def __init__(self, games: list, expected: list[float], cache: Path):
        x, y, game, season, self.coverage = [], [], [], [], {}
        for i, ((s, _, g), e) in enumerate(zip(games, expected)):
            rows = game_rows(load_plays(cache, g.id), g, e)
            total, used = self.coverage.get(s, (0, 0))
            self.coverage[s] = (total + 1, used + bool(rows))
            if rows:
                x.append(np.array(rows, dtype=np.float32))
                y.append(np.full(len(rows), g.home_score > g.away_score, float))
                game.append(np.full(len(rows), i))
                season.append(np.full(len(rows), s))
        self.x, self.y = np.concatenate(x), np.concatenate(y)
        self.game, self.season = np.concatenate(game), np.concatenate(season)


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def fit_slope(z: np.ndarray, y: np.ndarray) -> float:
    """One-variable logistic regression through the origin."""
    w = 1.6
    for _ in range(30):
        p = 1 / (1 + np.exp(-np.clip(w * z, -35, 35)))
        w -= np.sum((p - y) * z) / np.sum(p * (1 - p) * z * z)
    return float(w)


def brier_metric(p, data):
    # With an init score, LightGBM passes raw log-odds plus the init score.
    return "brier", brier(p, data.get_label()), False


def cross_validate(x, y, game, params: dict = PARAMS) -> tuple[int, float]:
    """Best number of trees by Brier score, keeping each game in one fold."""
    slope = fit_slope(x[:, PRIOR_Z], y)
    ids = np.unique(game)
    fold_of = dict(zip(np.random.default_rng(0).permutation(ids),
                       np.arange(len(ids)) % FOLDS))
    fold = np.array([fold_of[g] for g in ids])[np.searchsorted(ids, game)]
    data = lgb.Dataset(x, y, init_score=slope * x[:, PRIOR_Z], free_raw_data=False)
    result = lgb.cv(params, data, MAX_ROUNDS, feval=brier_metric,
                    folds=[(np.flatnonzero(fold != f), np.flatnonzero(fold == f))
                           for f in range(FOLDS)],
                    callbacks=[lgb.early_stopping(100, verbose=False)])
    curve = result["valid brier-mean"]
    return len(curve), curve[-1]


def train(x, y, rounds: int, models: int, params: dict = PARAMS) -> Model:
    slope = fit_slope(x[:, PRIOR_Z], y)
    return Model([lgb.train(params | {"seed": seed},
                            lgb.Dataset(x, y, init_score=slope * x[:, PRIOR_Z]),
                            rounds) for seed in range(models)], slope)


def report(name: str, model: Model, x, y, game) -> dict:
    p = model.predict(x)
    formula = Model(slope=model.slope).predict(x)
    tip = np.r_[True, game[1:] != game[:-1]]
    out = {"games": int(tip.sum()), "plays": len(y), "brier": brier(p, y),
           "brier_formula": brier(formula, y),
           "brier_pregame": brier(p[tip], y[tip]),
           "pregame_accuracy": float(np.mean((p[tip] > 0.5) == y[tip]))}
    print(f"\n{name}: {out['games']} games, {out['plays']} plays")
    print(f"  Brier {out['brier']:.4f} (formula alone {out['brier_formula']:.4f}, "
          f"always 50% 0.2500)")
    print(f"  at tip-off: Brier {out['brier_pregame']:.4f}, "
          f"picks {out['pregame_accuracy']:.1%} of winners")
    left = x[:, SECONDS_LEFT]
    for label, low, high in (("1st half", 1200, 2401), ("20-10 min left", 600, 1200),
                             ("10-5 min", 300, 600), ("5-2 min", 120, 300),
                             ("last 2 min", -1, 120)):
        m = (left > low) & (left <= high) if low >= 0 else left <= high
        print(f"  {label:15} Brier {brier(p[m], y[m]):.4f} "
              f"(formula {brier(formula[m], y[m]):.4f})")
    print("  predicted -> actual: " + ", ".join(
        f"{p[b].mean():.2f}->{y[b].mean():.2f}"
        for b in (np.digitize(p, np.arange(0.1, 1, 0.1)) == i for i in range(10))
        if b.any()))
    return out


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--first", type=int, required=True)
    args.add_argument("--last", type=int, required=True)
    args.add_argument("--models", type=int, default=5)
    args.add_argument("--cache", type=Path, default=Path("data"))
    args.add_argument("--out", type=Path, default=Path("models"))
    a = args.parse_args()
    if a.last <= a.first:
        raise SystemExit("need at least two seasons: the last one is the test")

    # Games after the last season are never trained on: a second, later test.
    yesterday = ncaa.game_day() - timedelta(days=1)
    seasons = [s for s in range(a.first, yesterday.year + 1)]
    games = download(seasons, a.cache, yesterday)
    k, carry = tune_ratings(games, a.first, a.last)
    own, strength = rate(games, k, carry)
    external = Ratings(a.out / "ratings")
    expected = [external.expected_margin(g.home, g.away, day, e)
                for (_, day, g), e in zip(games, own)]
    d = Data(games, expected, a.cache)
    for season, (total, used) in sorted(d.coverage.items()):
        print(f"{season}-{season % 100 + 1}: {total} results, "
              f"{used} with usable play-by-play")
    print(f"ratings: k={k}, carry={carry}")

    pick = lambda m: (d.x[m], d.y[m], d.game[m])
    x, y, game = pick(d.season < a.last)
    rounds, cv = cross_validate(x, y, game)
    print(f"cross-validation: {rounds} trees, Brier {cv:.4f}")
    results = {"test": report(f"TEST {a.last}-{a.last % 100 + 1}",
                              train(x, y, rounds, a.models),
                              *pick(d.season == a.last))}

    # Ship a model refit on every season through the last one.
    x, y, _ = pick(d.season <= a.last)
    final = train(x, y, rounds, a.models)
    if (d.season > a.last).any():
        results["later"] = report("LATER GAMES, shipped model",
                                  final, *pick(d.season > a.last))
    gain = np.mean([b.feature_importance("gain") for b in final.boosters], axis=0)
    print("\ninput importance: " + ", ".join(
        f"{NAMES[i]} {gain[i] / gain.sum():.0%}" for i in np.argsort(-gain)))

    a.out.mkdir(parents=True, exist_ok=True)
    files = []
    for i, booster in enumerate(final.boosters):
        files.append(f"lgbm-{i}.txt")
        booster.save_model(str(a.out / files[-1]))
    (a.out / "model.json").write_text(json.dumps({
        "files": files, "slope": final.slope, "trees": rounds,
        "seasons": [a.first, a.last], "results": results,
        "ratings_through": str(yesterday), "k": k, "carry": carry,
        "team_ratings": {t: round(r, 2)
                         for t, r in sorted(strength.ratings.items())},
    }, indent=1))


if __name__ == "__main__":
    main()
