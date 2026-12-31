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

from . import dataset, ncaa, transfers
from .dataset import Table
from .features import AT, MONOTONE, NAMES, flip
from .matchup import BETWEEN, EXTRAS, fit_weights, walk
from .model import Bundle, Model, sigmoid
from .ratings import Ratings
from .strength import rate

# Plays within a game share one outcome, so the games are the real sample. Each
# model sees a random slice of the plays, small trees and big leaves.
PARAMS = {
    "objective": "binary", "metric": "None", "learning_rate": 0.05,
    "num_leaves": 8, "min_data_in_leaf": 5000, "lambda_l2": 100.0,
    "feature_fraction": 0.5, "monotone_constraints": MONOTONE, "verbosity": -1,
}
SLICE = 0.15
STEP = 25
MAX_ROUNDS = 300


def brier(p, y, seconds=None) -> float:
    return float(np.average((p - y) ** 2, weights=seconds))


def fit_slope(z: np.ndarray, y: np.ndarray) -> float:
    """One-variable logistic regression through the origin."""
    w = 1.4
    for _ in range(20):
        p = sigmoid(w * z)
        w -= np.sum((p - y) * z) / np.sum(p * (1 - p) * z * z)
    return float(w)


def train(t: Table, rounds: int, models: int, params: dict = PARAMS,
          part: float = SLICE, use: np.ndarray | None = None) -> Model:
    """Each game is learned twice, once from each bench. `use` picks the rows,
    without copying the whole table."""
    use = np.ones(len(t.y), bool) if use is None else use
    z, y = t.x[use, AT["prior_z"]].astype(float), t.y[use]
    slope = fit_slope(np.r_[z, -z], np.r_[y, 1 - y])
    boosters = []
    for seed in range(models):
        keep = np.random.default_rng(seed).random(len(t.y)) < part
        keep &= use
        x, y = np.r_[t.x[keep], flip(t.x[keep])], np.r_[t.y[keep], 1 - t.y[keep]]
        data = lgb.Dataset(x, y, init_score=slope * x[:, AT["prior_z"]],
                           feature_name=NAMES)
        boosters.append(lgb.train(params | {"seed": seed}, data, rounds))
    return Model(boosters, slope)


def choose_rounds(t: Table, last: int, params: dict = PARAMS) -> tuple[int, float]:
    """Number of trees that did best on the two seasons before `last`, each
    trained only on the seasons before it."""
    total = Counter()
    seasons = np.unique(t.season[t.season < last])[-2:]
    for season in seasons:
        model = train(t, MAX_ROUNDS, 1, params, use=t.season < season)
        held = t.where((t.season == season) & (np.arange(len(t.y)) % 3 == 0))
        whole = model.boosters[0]
        for n in range(STEP, MAX_ROUNDS + 1, STEP):
            model.boosters = [lgb.Booster(model_str=whole.model_to_string(num_iteration=n))]
            total[n] += brier(model.predict(held.x), held.y, held.seconds) / len(seasons)
    best = min(total, key=total.get)
    return best, float(total[best])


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
    args.add_argument("--espn", type=Path, required=True, help="folder of ESPN season files")
    args.add_argument("--table", type=Path, help="also save the training rows here")
    args.add_argument("--models", type=int, default=5)
    args.add_argument("--cache", type=Path, default=Path("data"))
    args.add_argument("--out", type=Path, default=Path("models"))
    a = args.parse_args()
    if a.last <= a.first:
        raise SystemExit("need at least two seasons: the last one is the test")

    # Games after the last season are never trained on: a second, later test.
    yesterday = ncaa.game_day() - timedelta(days=1)
    results, ids, cities = dataset.load_history(a.first, a.cache, a.espn, yesterday)
    facts, matchup = dataset.load_facts(a.espn, results, cities)
    matchup.lower = transfers.load(a.out)
    views, strength = rate(results, leagues=dataset.leagues(results, facts))
    members = dataset.division_one(results)
    division_one = np.array([(r.season, r.home) in members and (r.season, r.away) in members
                             for r in results])
    season = np.array([r.season for r in results])
    rows = walk(results, facts, views, matchup)
    matchup.weights = fit_weights(
        rows, results, division_one & (season > a.first) & (season < a.last))
    print("pregame weights:", dict(zip(["rating", "home"] + EXTRAS + BETWEEN, matchup.weights)))
    external = Ratings(a.out / "ratings")
    lined = np.array([f.line is not None for f in facts])
    print(f"closing lines for {lined[division_one].mean():.0%} of Division I games")
    for view, r, row, f in zip(views, results, rows, facts):
        matchup.adjust(view, row[2:-2])
        view.expected = external.expected_margin(r.home, r.away, r.day, view.expected)
        if f.line is not None:
            view.use_line(f.line)

    games, players = dataset.load_games(results, ids, a.cache, a.old)
    have = {g.result for g in games}
    tables = [dataset.build([g for g in games if division_one[g.result]], views)]
    del games
    tables += [t for _, t in dataset.espn_tables(a.espn, results, views, have)]
    t = dataset.join(tables)
    del tables
    if a.table:
        np.savez(a.table, x=t.x, y=t.y, game=t.game, season=t.season, seconds=t.seconds)
    first = np.r_[True, t.game[1:] != t.game[:-1]]
    used = Counter(t.season[first].tolist())
    for year, n in sorted(Counter(season.tolist()).items()):
        print(f"{year}: {n} results, {used[year]} Division I games with usable play-by-play")

    rounds, cv = choose_rounds(t, a.last)
    print(f"cross-validation: {rounds} trees, Brier per second {cv:.4f}", flush=True)
    info = {"seasons": [a.first, a.last], "trees": rounds, "inputs": NAMES,
            "ratings_through": str(yesterday),
            "test": report(f"TEST {a.last}", train(t, rounds, a.models, use=t.season < a.last),
                           t.where(t.season == a.last))}

    # Ship a model refit on every season through the last one.
    final = train(t, rounds, a.models, use=t.season <= a.last)
    if (t.season > a.last).any():
        info["later"] = report("LATER GAMES, shipped model", final,
                               t.where(t.season > a.last))
    gain = np.mean([b.feature_importance("gain") for b in final.boosters], axis=0)
    info["importance"] = {NAMES[i]: round(float(gain[i] / gain.sum()), 4)
                          for i in np.argsort(-gain)}
    print("\nshare of the corrections:", info["importance"])
    Bundle(final, strength, matchup, players, info).save(a.out)


if __name__ == "__main__":
    main()
