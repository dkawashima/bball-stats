"""Backfill past games and fit the logistic regression.

    python -m winprob.train --start 20251103 --end 20260315
"""
import argparse
import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np

from . import ncaa
from .model import REGULATION, Model, features
from .ratings import HOME_EDGE, Ratings


def game_rows(pbp: dict, game: ncaa.Game,
              expected: float = HOME_EDGE) -> list[tuple[list[float], int]]:
    """One (features, home_won) row per play."""
    plays = ncaa.parse_plays(pbp)
    final = game.home_score - game.away_score
    # Skip canceled games and play-by-play that stops short of the final score.
    if not plays or final == 0 or plays[-1][2:] != (game.home_score, game.away_score):
        return []
    rows = []
    for period, clock, home, away in plays:
        left = ncaa.period_seconds_left(period, clock)
        if left is not None:
            rows.append((features(home - away, left, expected), int(final > 0)))
    return rows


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


def log_loss(model: Model, x: np.ndarray, y: np.ndarray) -> float:
    if model.weights is None:  # prior: features already carry margin and spread
        # At a full game's time left, predict() uses these two values unscaled.
        p = np.array([model.predict(r[1], REGULATION, expected=r[2]) for r in x])
    else:
        p = 1 / (1 + np.exp(-np.clip(x @ np.array(model.weights), -35, 35)))
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def backfill(start: date, end: date, cache: Path, ratings: Ratings) -> list[list]:
    """Returns games in date order; each is a list of rows. Caches raw JSON."""
    cache.mkdir(parents=True, exist_ok=True)
    games = []
    with httpx.Client(timeout=30) as client:
        day = start
        while day <= end:
            for g in ncaa.fetch_scoreboard(client, day):
                if g.state != "post":
                    continue
                path = cache / f"{g.id}.json"
                if not path.exists():
                    try:
                        path.write_text(json.dumps(ncaa.fetch_pbp(client, g.id)))
                    except (httpx.HTTPError, RuntimeError) as error:
                        print("skipping", g.id, error)
                        continue
                    time.sleep(0.2)  # go easy on NCAA's servers
                rows = game_rows(json.loads(path.read_text()), g,
                                 ratings.expected_margin(g.home, g.away, day))
                if rows:
                    games.append(rows)
            print(day, len(games), "games")
            day += timedelta(days=1)
    return games


def main() -> None:
    parse = lambda s: datetime.strptime(s, "%Y%m%d").date()
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--start", type=parse, required=True)
    args.add_argument("--end", type=parse, required=True)
    args.add_argument("--cache", type=Path, default=Path("data"))
    args.add_argument("--out", type=Path, default=Path("models/model.json"))
    args.add_argument("--ratings", type=Path, default=Path("models/ratings"))
    a = args.parse_args()
    ratings = Ratings(a.ratings)
    if not (ratings.history or ratings.pregame):
        print(f"no ratings in {a.ratings}; training without team strength")

    games = backfill(a.start, a.end, a.cache, ratings)
    if ratings.unmatched:
        print("teams with no earlier rating:", ", ".join(sorted(ratings.unmatched)))
    if len(games) < 10:
        raise SystemExit(f"only {len(games)} usable games; widen the date range")
    # Split by game and by date, so no game or future result leaks into training.
    cut = int(len(games) * 0.8)
    stack = lambda gs: (np.array([r[0] for g in gs for r in g]),
                        np.array([r[1] for g in gs for r in g], dtype=float))
    x_train, y_train = stack(games[:cut])
    x_test, y_test = stack(games[cut:])
    weights = fit(x_train, y_train).tolist()
    trained = log_loss(Model(weights), x_test, y_test)
    print(f"held-out log loss: trained {trained:.4f}, "
          f"prior {log_loss(Model(), x_test, y_test):.4f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"weights": weights, "games": cut,
                                 "held_out_log_loss": trained}))


if __name__ == "__main__":
    main()
