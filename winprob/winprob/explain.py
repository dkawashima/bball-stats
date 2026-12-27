"""Exact Shapley importance for a trained model.

per_feature(): log-odds. TreeSHAP is exact for the LightGBM part, and the
formula depends on only six inputs, so all 64 combinations are tried. Log-odds
add up, so the two parts do too.

per_group(): the Brier score itself. Every one of the 2^n combinations of the
groups below is scored, with unknown groups filled in from other moments of
other games and derived inputs recomputed. The values add up exactly to the gap
between knowing nothing and the full model.
"""
from itertools import combinations
from math import factorial

import numpy as np

from .features import AT, NAMES, REGULATION, prior_z
from .model import Model

FORMULA = ["margin", "seconds_left", "expected_margin", "expected_total",
           "possession", "points_coming"]
GROUPS = {
    "score margin": ["margin"],
    "time left": ["seconds_left", "overtime"],
    "team strength and court": ["expected_margin", "neutral", "doubt", "season_day",
                                "has_line", "line_minus_rating"],
    "possession and shot clock": ["possession", "after_basket", "shot_clock"],
    "free throws to come": ["shots_coming", "points_coming", "shooter_pct"],
    "team fouls and timeouts": ["home_fouls", "away_fouls", "home_timeouts",
                                "away_timeouts"],
    "pace": ["expected_total", "projected_total"],  # holds points so far
    "last four minutes": ["run"],
    "players on the floor": ["home_regulars", "away_regulars", "lineup_edge",
                             "floor_ft", "tired"],
    "game stats so far": ["three_luck", "turnover_edge", "rebound_edge",
                          "foul_trouble"],
}


def formula(x: np.ndarray) -> np.ndarray:
    c = lambda n: x[..., AT[n]]
    return prior_z(c("margin"), c("seconds_left"), c("expected_margin"),
                   c("expected_total"), c("possession"), c("points_coming"))


def shapley(value, n: int) -> np.ndarray:
    """value: {frozenset of players: array}. Exact, by definition."""
    out = []
    for i in range(n):
        rest = [j for j in range(n) if j != i]
        out.append(sum(
            factorial(k) * factorial(n - k - 1) / factorial(n)
            * (value[frozenset(s) | {i}] - value[frozenset(s)])
            for k in range(n) for s in combinations(rest, k)))
    return np.array(out)


def subsets(n: int):
    return (frozenset(s) for k in range(n + 1) for s in combinations(range(n), k))


def per_feature(model: Model, x: np.ndarray, others: np.ndarray) -> dict:
    """{input: average absolute change in log-odds}"""
    x, others = x.astype(float), others.astype(float)
    total = np.mean([b.predict(x, pred_contrib=True)[:, :-1]
                     for b in model.boosters], axis=0)
    columns = [AT[n] for n in FORMULA]
    value = {}
    for s in subsets(len(columns)):
        mixed = np.repeat(others[None], len(x), axis=0)
        for i in s:
            mixed[:, :, columns[i]] = x[:, None, columns[i]]
        value[s] = model.slope * formula(mixed).mean(axis=1)
    total[:, columns] += shapley(value, len(columns)).T
    size = np.abs(total).mean(axis=0)
    return {NAMES[i]: float(size[i]) for i in np.argsort(-size)}


def per_group(model: Model, x: np.ndarray, y: np.ndarray,
              others: np.ndarray) -> dict:
    """{group: Brier points removed}. y is 1 where the home team won."""
    x, others = x.astype(float), others.astype(float)
    groups = [[AT[n] for n in names] for names in GROUPS.values()]
    left, total = AT["seconds_left"], AT["expected_total"]

    def points(a):  # so far, which is what the pace group really knows
        return a[..., AT["projected_total"]] - a[..., total] * a[..., left] / REGULATION

    x, others = x.copy(), others.copy()
    x[:, AT["projected_total"]], others[:, AT["projected_total"]] = points(x), points(others)
    value = {}
    for s in subsets(len(groups)):
        mixed = np.repeat(others[None], len(x), axis=0)
        for i in s:
            mixed[:, :, groups[i]] = x[:, None, groups[i]]
        share = mixed[..., left] / REGULATION
        mixed[..., AT["projected_total"]] += mixed[..., total] * share
        mixed[..., AT["versus_expected"]] = (
            mixed[..., AT["margin"]] - mixed[..., AT["expected_margin"]] * (1 - share))
        mixed[..., AT["prior_z"]] = formula(mixed)
        p = model.predict(mixed.reshape(-1, x.shape[1])).reshape(mixed.shape[:2])
        value[s] = -np.mean((p.mean(axis=1) - y) ** 2)
    parts = shapley(value, len(groups))
    out = {name: float(v) for name, v in sorted(zip(GROUPS, parts), key=lambda q: -q[1])}
    out["knowing nothing"] = -float(value[frozenset()])
    out["full model"] = -float(value[frozenset(range(len(groups)))])
    return out
