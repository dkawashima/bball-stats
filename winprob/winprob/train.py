"""Train the LightGBM set and test it on seasons it has never seen.

    python -m winprob.train --first 2021 --last 2025 --old ../gamezoneR-data

A season is named by the year it starts in: 2025 is 2025-26. Needs the caches
from winprob.download. The score to minimize is Brier: the mean squared error
of the probability, here averaged over every second of regulation.
"""
import argparse
from collections import Counter
from datetime import timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np

from . import dataset, ncaa
from .dataset import Table
from .features import AT, MONOTONE, NAMES, flip
from .model import Bundle, Model, sigmoid
from .ratings import Ratings
from .strength import rate

# Plays within a game share one outcome, so a few thousand games are the real
# sample. Small trees and big leaves keep the model from memorizing games.
PARAMS = {
    "objective": "binary", "metric": "None", "learning_rate": 0.03,
    "num_leaves": 8, "min_data_in_leaf": 20000, "lambda_l2": 100.0,
    "bagging_fraction": 0.3, "bagging_freq": 1, "feature_fraction": 0.5,
    "monotone_constraints": MONOTONE, "verbosity": -1,
}
FOLDS = 5
STEP = 50
MAX_ROUNDS = 500


def brier(p, y, seconds=None) -> float:
    return float(np.average((p - y) ** 2, weights=seconds))


def fit_slope(z: np.ndarray, y: np.ndarray) -> float:
    """One-variable logistic regression through the origin."""
    w = 1.4
    for _ in range(20):
        p = sigmoid(w * z)
        w -= np.sum((p - y) * z) / np.sum(p * (1 - p) * z * z)
    return float(w)


def train(t: Table, rounds: int, models: int, params: dict = PARAMS) -> Model:
    """Each game is learned twice, once from each bench."""
    x, y = np.r_[t.x, flip(t.x)], np.r_[t.y, 1 - t.y]
    z = x[:, AT["prior_z"]]
    slope = fit_slope(z, y)
    data = lgb.Dataset(x, y, init_score=slope * z, feature_name=NAMES,
                       free_raw_data=False)
    return Model([lgb.train(params | {"seed": seed}, data, rounds)
                  for seed in range(models)], slope)


def choose_rounds(t: Table, params: dict = PARAMS) -> tuple[int, float]:
    """Number of trees with the best Brier score on held-out games."""
    ids = np.unique(t.game)
    fold = np.zeros(ids.max() + 1, int)
    fold[ids] = np.random.default_rng(0).permutation(len(ids)) % FOLDS
    fold, total = fold[t.game], Counter()
    for f in range(FOLDS):
        model, held = train(t.where(fold != f), MAX_ROUNDS, 1, params), t.where(fold == f)
        whole = model.boosters[0]
        for n in range(STEP, MAX_ROUNDS + 1, STEP):
            model.boosters = [lgb.Booster(model_str=whole.model_to_string(num_iteration=n))]
            p = model.predict(held.x)
            total[n] += np.sum(held.seconds * (p - held.y) ** 2)
    best = min(total, key=total.get)
    return best, float(total[best] / t.seconds.sum())


PHASES = (("1st half", 1200, 2400), ("20-10 min left", 600, 1200),
          ("10-5 min left", 300, 600), ("5-2 min left", 120, 300),
          ("last 2 min", 0, 120))


def report(name: str, model: Model, t: Table) -> dict:
    p, formula = model.predict(t.x), Model(slope=model.slope).predict(t.x)
    # Resample whole games for an honest margin of error.
    _, which = np.unique(t.game, return_inverse=True)
    loss = np.bincount(which, t.seconds * (p - t.y) ** 2)
    time = np.bincount(which, t.seconds)
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(loss), (1000, len(loss)))
    spread = float(np.std(loss[picks].sum(1) / time[picks].sum(1)))
    tip = np.r_[True, t.game[1:] != t.game[:-1]]
    out = {"games": len(loss), "plays": len(p),
           "brier_per_second": brier(p, t.y, t.seconds), "margin_of_error": 2 * spread,
           "brier_per_play": brier(p, t.y),
           "formula_per_second": brier(formula, t.y, t.seconds),
           "wrong_side": float(np.average((p > 0.5) != t.y, weights=t.seconds)),
           "tipoff_brier": brier(p[tip], t.y[tip]),
           "tipoff_accuracy": float(np.mean((p[tip] > 0.5) == t.y[tip])),
           "phases": {}, "calibration": []}
    # The hardest seconds: up 1-3, the other team has the ball, 10 or fewer left.
    margin, ball = t.x[:, AT["margin"]], t.x[:, AT["possession"]]
    m = ((t.x[:, AT["seconds_left"]] <= 10) & (abs(margin) >= 1)
         & (abs(margin) <= 3) & (margin * ball < 0))
    if m.any():
        lead = margin[m] > 0
        out["late_lead"] = [float(np.mean(np.where(lead, p[m], 1 - p[m]))),
                            float(np.mean(t.y[m] == lead))]
    left = t.x[:, AT["seconds_left"]]
    for label, low, high in PHASES:
        m = (left > low) & (left <= high) & (t.x[:, AT["overtime"]] == 0)
        out["phases"][label] = [brier(p[m], t.y[m], t.seconds[m]),
                                brier(formula[m], t.y[m], t.seconds[m])]
    band = np.minimum((p * 10).astype(int), 9)
    for i in range(10):
        m = band == i
        if m.any():
            out["calibration"].append([float(np.average(p[m], weights=t.seconds[m] + 1e-9)),
                                       float(np.average(t.y[m], weights=t.seconds[m] + 1e-9))])
    print(f"\n{name}: {out['games']} games, {out['plays']} plays")
    print(f"  Brier per second {out['brier_per_second']:.4f} +/- {2 * spread:.4f} "
          f"(formula alone {out['formula_per_second']:.4f}); "
          f"per play {out['brier_per_play']:.4f}")
    print(f"  wrong side of 50% {out['wrong_side']:.1%} of the time")
    print(f"  at tip-off: Brier {out['tipoff_brier']:.4f}, "
          f"picks {out['tipoff_accuracy']:.1%} of winners")
    for label, (ours, plain) in out["phases"].items():
        print(f"  {label:15} {ours:.4f} (formula {plain:.4f})")
    if m_late := out.get("late_lead"):
        print(f"  up 1-3, other team's ball, last 10 seconds: says {m_late[0]:.3f}, "
              f"wins {m_late[1]:.3f}")
    print("  predicted -> actual: " + ", ".join(
        f"{a:.2f}->{b:.2f}" for a, b in out["calibration"]))
    return out


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--first", type=int, required=True)
    args.add_argument("--last", type=int, required=True)
    args.add_argument("--old", type=Path, help="clone of gamezoneR-data")
    args.add_argument("--models", type=int, default=5)
    args.add_argument("--cache", type=Path, default=Path("data"))
    args.add_argument("--out", type=Path, default=Path("models"))
    a = args.parse_args()
    if a.last <= a.first:
        raise SystemExit("need at least two seasons: the last one is the test")

    # Games after the last season are never trained on: a second, later test.
    yesterday = ncaa.game_day() - timedelta(days=1)
    seasons = [s for s in range(a.first, yesterday.year + 1)]
    results, ids, cities = dataset.load_results(seasons, a.cache, yesterday)
    views, strength = rate(results)
    external = Ratings(a.out / "ratings")
    for view, r in zip(views, results):
        view.expected = external.expected_margin(r.home, r.away, r.day, view.expected)
    games, players = dataset.load_games(results, ids, a.cache, a.old)
    members = dataset.division_one(results)
    games = [g for g in games if all((g.season, team) in members for team in
             (results[g.result].home, results[g.result].away))]
    t = dataset.build(games, views)
    used = Counter(games[i].season for i in np.unique(t.game))
    for season, n in sorted(Counter(r.season for r in results).items()):
        print(f"{season}: {n} results, {used[season]} Division I games with usable play-by-play")

    past = t.where(t.season < a.last)
    rounds, cv = choose_rounds(past)
    print(f"cross-validation: {rounds} trees, Brier per second {cv:.4f}", flush=True)
    info = {"seasons": [a.first, a.last], "trees": rounds, "inputs": NAMES,
            "ratings_through": str(yesterday),
            "test": report(f"TEST {a.last}", train(past, rounds, a.models),
                           t.where(t.season == a.last))}

    # Ship a model refit on every season through the last one.
    final = train(t.where(t.season <= a.last), rounds, a.models)
    if (t.season > a.last).any():
        info["later"] = report("LATER GAMES, shipped model", final,
                               t.where(t.season > a.last))
    gain = np.mean([b.feature_importance("gain") for b in final.boosters], axis=0)
    info["importance"] = {NAMES[i]: round(float(gain[i] / gain.sum()), 4)
                          for i in np.argsort(-gain)}
    print("\nshare of the corrections:", info["importance"])
    Bundle(final, strength, cities, players, info).save(a.out)


if __name__ == "__main__":
    main()
