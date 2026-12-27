"""Download past seasons, fit the model and test it on the latest full season.

    python -m winprob.train --first 2021 --last 2025

A season is named by the year it starts in: 2025 is 2025-26.
"""
import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import ncaa
from .download import download, load_plays
from .model import REGULATION, Model, features
from .ratings import HOME_EDGE, Ratings
from .strength import Strength


def game_rows(plays: list, game: ncaa.Game,
              expected: float = HOME_EDGE) -> list[tuple[list[float], int]]:
    """One (features, home_won) row per distinct score and clock."""
    final = game.home_score - game.away_score
    # Skip play-by-play that is missing or stops short of the final score.
    if (not plays or final == 0
            or tuple(plays[-1][2:4]) != (game.home_score, game.away_score)):
        return []
    rows, seen = [], set()
    for period, clock, home, away, *_ in plays:
        left = ncaa.period_seconds_left(period, clock)
        state = (period, left, home - away)
        if left is not None and home >= 0 and state not in seen:
            seen.add(state)
            rows.append((features(home - away, left, expected), int(final > 0)))
    return rows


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


def tune(games: list, first: int, test: int) -> tuple[float, float]:
    """Pick the rating settings by margin error, without the test season."""
    def error(setting):
        expected, _ = rate(games, *setting)
        return np.mean([(g.home_score - g.away_score - e) ** 2
                        for (s, _, g), e in zip(games, expected)
                        if first < s < test])
    return min(((k, c) for k in (0.05, 0.08, 0.12, 0.16)
                for c in (0.5, 0.7, 0.9)), key=error)


def fit(x: np.ndarray, y: np.ndarray, l2: float = 1e-3, steps: int = 50) -> np.ndarray:
    """Newton's method for L2-regularized logistic regression."""
    w = np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -35, 35)))
        grad = x.T @ (p - y) + l2 * w
        hess = (x * (p * (1 - p))[:, None]).T @ x + l2 * np.eye(len(w))
        delta = np.linalg.solve(hess, grad)
        w -= delta
        if np.abs(delta).max() < 1e-8:
            break
    return w


def predict_rows(model: Model, x: np.ndarray) -> np.ndarray:
    if model.weights is None:
        # At a full game's time left, predict() uses these two values unscaled.
        return np.array([model.predict(r[1], REGULATION, expected=r[2]) for r in x])
    return 1 / (1 + np.exp(-np.clip(x @ np.array(model.weights), -35, 35)))


def log_loss(model: Model, x: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(predict_rows(model, x), 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--first", type=int, required=True)
    args.add_argument("--last", type=int, required=True)
    args.add_argument("--cache", type=Path, default=Path("data"))
    args.add_argument("--out", type=Path, default=Path("models/model.json"))
    args.add_argument("--ratings", type=Path, default=Path("models/ratings"))
    a = args.parse_args()
    if a.last <= a.first:
        raise SystemExit("need at least two seasons: the last one is the test")
    external = Ratings(a.ratings)
    yesterday = ncaa.game_day() - timedelta(days=1)

    games = download(list(range(a.first, a.last + 1)), a.cache, yesterday)
    k, carry = tune(games, a.first, a.last)
    expected, _ = rate(games, k, carry)

    xs, ys, seasons, fracs, coverage = [], [], [], [], {}
    for (season, day, g), e in zip(games, expected):
        rows = game_rows(load_plays(a.cache, g.id), g,
                         external.expected_margin(g.home, g.away, day, e))
        total, used = coverage.get(season, (0, 0))
        coverage[season] = (total + 1, used + bool(rows))
        if rows:
            xs.append(np.array([r[0] for r in rows]))
            ys.append(rows[0][1])
            seasons.append(season)
            # The same plays with expected = 1 give sqrt(fraction of time left).
            unit = game_rows(load_plays(a.cache, g.id), g, 1.0)
            fracs.append(np.array([r[0][2] for r in unit]) ** 2)
    for season, (total, used) in sorted(coverage.items()):
        print(f"{season}: {total} results, {used} with complete play-by-play")

    stack = lambda keep: (
        np.concatenate([x for x, s in zip(xs, seasons) if keep(s)]),
        np.concatenate([np.full(len(x), y, float)
                        for x, y, s in zip(xs, ys, seasons) if keep(s)]))
    x_train, y_train = stack(lambda s: s < a.last)
    x_test, y_test = stack(lambda s: s == a.last)
    weights = fit(x_train, y_train).tolist()
    trained = Model(weights)

    # Same model with every home team rated alike: one constant expected margin.
    flat = []
    for x, keep in ((x_train, lambda s: s < a.last), (x_test, lambda s: s == a.last)):
        x = x.copy()
        x[:, 2] = HOME_EDGE * np.concatenate(
            [np.sqrt(f) for f, s in zip(fracs, seasons) if keep(s)])
        flat.append(x)
    baseline = Model(fit(flat[0], y_train).tolist())
    loss = log_loss(trained, x_test, y_test)
    print(f"test season {a.last}: log loss {loss:.4f}, "
          f"without team strength {log_loss(baseline, flat[1], y_test):.4f}")
    p = predict_rows(trained, x_test)
    print("calibration (predicted -> actual home win rate):")
    for low in np.arange(0, 1, 0.1):
        band = (p >= low) & (p < low + 0.1 if low < 0.89 else p <= 1)
        if band.any():
            print(f"  {p[band].mean():.2f} -> {y_test[band].mean():.2f}")
    tips = np.array([x[0] for x, s in zip(xs, seasons) if s == a.last])
    won = np.array([y for y, s in zip(ys, seasons) if s == a.last])
    accuracy = float(np.mean((predict_rows(trained, tips) > 0.5) == won))
    print(f"pregame pick accuracy: {accuracy:.1%} of {len(won)} games")

    # Bring ratings up to date with the current season's results.
    later = [s for s in range(a.last + 1, yesterday.year + 1)
             if date(s, 11, 1) <= yesterday]
    recent = download(later, a.cache, yesterday, plays=False)
    _, strength = rate(games + recent, k, carry)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({
        "weights": weights, "seasons": [a.first, a.last],
        "train_games": sum(s < a.last for s in seasons),
        "test_log_loss": loss, "test_pregame_accuracy": accuracy,
        "ratings_through": str(yesterday), "k": k, "carry": carry,
        "team_ratings": {t: round(r, 2)
                         for t, r in sorted(strength.ratings.items())},
    }, indent=1))


if __name__ == "__main__":
    main()
