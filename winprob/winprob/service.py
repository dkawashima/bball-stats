"""API plus a background poller, in one process."""
import asyncio
import logging
import os
import time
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

    def update(self, games: list[ncaa.Game]) -> None:
        current = {}
        for g in games:
            history = self.games.get(g.id, {}).get("history", [])
            expected = self.ratings.expected_margin(g.home, g.away, ncaa.game_day())
            row = asdict(g) | {"expected_margin": round(expected, 1), "history": history, "home_win_prob": None}
            # A "post" game with a level score was postponed or canceled.
            postponed = g.state == "post" and g.home_score == g.away_score
            if g.seconds_left is None:
                log.warning("unreadable clock: %r %r", g.period, g.clock)
            elif not postponed:
                p = round(self.model.predict(g.home_score - g.away_score,
                                             g.seconds_left,
                                             final=g.state == "post",
                                             expected=expected), 4)
                row["home_win_prob"] = p
                point = [g.period, g.clock, g.home_score, g.away_score, p]
                if g.state == "in" and (not history or history[-1] != point):
                    history.append(point)
            current[g.id] = row
        self.games = current

    async def run(self) -> None:
        with httpx.Client(timeout=10) as client:
            while True:
                try:
                    self.update(await asyncio.to_thread(ncaa.fetch_scoreboard, client))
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
    return [{k: v for k, v in g.items() if k != "history"}
            for g in tracker.games.values()]


@app.get("/games/{game_id}")
def game(game_id: str):
    if game_id not in tracker.games:
        raise HTTPException(404, "game not on today's scoreboard")
    return tracker.games[game_id]
