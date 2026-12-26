"""API plus a background poller, in one process."""
import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import asdict

import httpx
from fastapi import FastAPI, HTTPException

from . import espn
from .model import Model

log = logging.getLogger("winprob")
POLL_SECONDS = float(os.getenv("POLL_SECONDS", "20"))


class Tracker:
    def __init__(self, model: Model):
        self.model = model
        self.games: dict[str, dict] = {}
        self.spreads: dict[str, float] = {}
        self.last_success: float | None = None

    def update(self, games: list[espn.Game]) -> None:
        current = {}
        for g in games:
            # The feed can drop the line after tip-off, so remember it.
            if g.spread is not None:
                self.spreads.setdefault(g.id, g.spread)
            spread = self.spreads.get(g.id, 0.0)
            previous = self.games.get(g.id, {}).get("history", [])
            row = asdict(g) | {"spread": spread, "history": previous,
                               "home_win_prob": None}
            # A "post" game with a level score was postponed or canceled.
            if not (g.state == "post" and g.home_score == g.away_score):
                left = espn.seconds_left(g.period, g.clock)
                p = self.model.predict(g.home_score - g.away_score, left, spread,
                                       final=g.state == "post")
                row["home_win_prob"] = round(p, 4)
                point = [g.period, g.clock, g.home_score, g.away_score, round(p, 4)]
                if g.state == "in" and (not previous or previous[-1] != point):
                    previous.append(point)
            current[g.id] = row
        self.games = current

    async def run(self) -> None:
        with httpx.Client(timeout=10) as client:
            while True:
                try:
                    self.update(await asyncio.to_thread(espn.fetch_scoreboard, client))
                    self.last_success = time.time()
                except Exception:
                    log.exception("poll failed")
                await asyncio.sleep(POLL_SECONDS)


tracker = Tracker(Model.load(os.getenv("MODEL_PATH", "models/model.json")))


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
