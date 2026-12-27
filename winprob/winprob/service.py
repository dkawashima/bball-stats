"""API plus a background poller, in one process."""
import asyncio
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict

import httpx
from fastapi import FastAPI, HTTPException

from . import ncaa
from .model import Model
from .ratings import Ratings

log = logging.getLogger("winprob")
POLL_SECONDS = float(os.getenv("POLL_SECONDS", "20"))


class Tracker:
    def __init__(self, model: Model, ratings: Ratings | None = None):
        self.model = model
        self.ratings = ratings or Ratings()
        self.games: dict[str, dict] = {}
        self.last_success: float | None = None

    def score_plays(self, plays: list, expected: float) -> list[dict]:
        """Home win probability after every play."""
        rows = []
        for period, clock, home, away, by_home, text in plays:
            left = ncaa.period_seconds_left(period, clock)
            if left is None or home < 0:  # the feed uses -99 for unknown scores
                continue
            rows.append({
                "period": period, "clock": clock, "home_score": home,
                "away_score": away, "by_home_team": by_home, "text": text,
                "home_win_prob": round(self.model.predict(
                    home - away, left, expected=expected), 4),
            })
        return rows

    def update(self, games: list[ncaa.Game], plays: dict[str, list]) -> None:
        current = {}
        for g in games:
            old = self.games.get(g.id, {})
            # Fix the pregame number once a game starts, so it can't drift.
            expected = old.get("expected_margin")
            if expected is None or g.state == "pre":
                expected = self.ratings.expected_margin(
                    g.home, g.away, ncaa.game_day(),
                    self.model.strength.expected(g.home, g.away))
            row = asdict(g) | {"expected_margin": round(expected, 1),
                               "home_win_prob": None,
                               "plays": old.get("plays", []),
                               "plays_final": old.get("plays_final", False)}
            # NCAA can correct earlier plays, so rescore the whole game.
            if plays.get(g.id):
                row["plays"] = self.score_plays(plays[g.id], expected)
                row["plays_final"] = g.state == "post"
            # A "post" game with a level score was postponed or canceled.
            if g.state == "post":
                if g.home_score != g.away_score:
                    row["home_win_prob"] = float(g.home_score > g.away_score)
            elif g.seconds_left is not None:
                row["home_win_prob"] = round(self.model.predict(
                    g.home_score - g.away_score, g.seconds_left,
                    expected=expected), 4)
            elif row["plays"]:
                row["home_win_prob"] = row["plays"][-1]["home_win_prob"]
            else:
                log.warning("unreadable clock: %r %r", g.period, g.clock)
            current[g.id] = row
        self.games = current

    def needs_plays(self, g: ncaa.Game) -> bool:
        """Live games every poll, finished games until their plays are in."""
        done = self.games.get(g.id, {}).get("plays_final", False)
        return g.state == "in" or (g.state == "post" and not done)

    def poll(self, client: httpx.Client, pool: ThreadPoolExecutor) -> None:
        games = ncaa.fetch_scoreboard(client)

        def fetch(g):
            try:
                return g.id, ncaa.parse_plays(ncaa.fetch_pbp(client, g.id))
            except Exception:
                log.exception("no plays for game %s", g.id)
                return g.id, []
        self.update(games, dict(pool.map(fetch, filter(self.needs_plays, games))))

    async def run(self) -> None:
        with httpx.Client(timeout=10) as client, ThreadPoolExecutor(4) as pool:
            while True:
                try:
                    await asyncio.to_thread(self.poll, client, pool)
                    self.last_success = time.time()
                except Exception:
                    log.exception("poll failed")
                await asyncio.sleep(POLL_SECONDS)


tracker = Tracker(Model.load(os.getenv("MODEL_PATH", "models/model.json")),
                  Ratings(os.getenv("RATINGS_DIR", "models/ratings")))


@asynccontextmanager
async def lifespan(_: FastAPI):
    task = asyncio.create_task(tracker.run())
    yield
    task.cancel()


app = FastAPI(title="CBB win probability", lifespan=lifespan)


@app.get("/health")
def health():
    age = None if tracker.last_success is None else time.time() - tracker.last_success
    return {"ok": True, "seconds_since_poll": age,
            "trained_model": tracker.model.weights is not None}


@app.get("/games")
def games():
    return [{k: v for k, v in g.items() if k != "plays"}
            for g in tracker.games.values()]


@app.get("/games/{game_id}")
def game(game_id: str):
    if game_id not in tracker.games:
        raise HTTPException(404, "game not on today's scoreboard")
    return tracker.games[game_id]
