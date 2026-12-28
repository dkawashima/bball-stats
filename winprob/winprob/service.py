"""API plus a background poller, in one process."""
import asyncio
import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict

import httpx
from fastapi import FastAPI, HTTPException

from . import feeds, ncaa
from .features import AT, decided, game_states
from .lineups import Lineups
from .model import Bundle
from .playtext import standardize
from .ratings import Ratings
from .strength import Pregame, is_neutral, season_day

log = logging.getLogger("winprob")
POLL_SECONDS = float(os.getenv("POLL_SECONDS", "20"))


def number(value: float, digits: int) -> float | None:
    """JSON has no NaN."""
    return None if math.isnan(value) else round(value, digits)


class Tracker:
    def __init__(self, bundle: Bundle, ratings: Ratings | None = None):
        self.bundle = bundle
        self.ratings = ratings or Ratings()
        self.games: dict[str, dict] = {}
        self.pregame: dict[str, Pregame] = {}
        self.cities: dict[str, str] = {}
        self.boxes: dict[str, dict] = {}
        self.lineup_known: set[str] = set()
        # Closing lines by both teams' names: (home team, points it is favored by)
        self.lines: dict[frozenset, tuple[str, float]] = {}
        self.markets: tuple[float, list] = 0, []  # when read, open Kalshi markets
        self.last_success: float | None = None

    def pregame_view(self, g: ncaa.Game) -> Pregame:
        m, city, day = self.bundle.matchup, self.cities.get(g.id, ""), ncaa.game_day()
        neutral = is_neutral(g.home, city, m.cities)
        view = self.bundle.strength.pregame(g.home, g.away, neutral)
        view.day = season_day(day)
        m.adjust(view, m.extras(g.home, g.away, day, neutral, city,
                                *self.starters(g).values()))
        view.available = m.available(g.home, g.away, *self.starters(g).values())
        view.expected = self.ratings.expected_margin(
            g.home, g.away, day, view.expected)
        listed, line = self.lines.get(frozenset((g.home, g.away)), (None, None))
        if listed:
            view.use_line(line if listed == g.home else -line)
        return view

    def starters(self, g: ncaa.Game) -> dict[str, list]:
        box = self.boxes.get(g.id, {})
        return {side: [p[0] for p in box.get(side, []) if p[1]]
                for side in ("home", "away")}

    def lineups(self, g: ncaa.Game) -> Lineups:
        return Lineups(self.bundle.teams.get(g.home), self.bundle.teams.get(g.away),
                       *self.starters(g).values())

    def score_plays(self, g: ncaa.Game, plays: list) -> list[dict]:
        """Home win probability after every play."""
        states = game_states(plays, self.pregame[g.id], self.lineups(g))
        if not states:
            return []
        rows, acted = [], standardize(plays)
        for (i, state), p in zip(states, self.bundle.model.predict(
                [s for _, s in states])):
            period, clock, _, _, side, _ = acted[i]
            text = plays[i][5]
            if decided(period, state):
                p = float(state[0] > 0)
            rows.append({
                "period": period, "clock": clock, "margin": state[0],
                "possession": {1: "home", -1: "away"}.get(state[AT["possession"]]),
                "by_home_team": {1: True, -1: False}.get(side),
                "text": text,
                "free_throws_coming": int(abs(state[AT["shots_coming"]])),
                "shooter_pct": number(state[AT["shooter_pct"]], 3),
                "shot_clock": number(state[AT["shot_clock"]], 0),
                "home_win_prob": round(float(p), 4),
            })
        return rows

    def from_scoreboard(self, g: ncaa.Game) -> float:
        """Used before any plays arrive."""
        period = 1 if g.seconds_left > 1200 else 2
        left = int(g.seconds_left) - (1200 if period == 1 else 0)
        clock = f"{left // 60}:{left % 60:02}"
        play = [period, clock, g.home_score, g.away_score, None, ""]
        (_, state), = game_states([play], self.pregame[g.id])
        return round(float(self.bundle.model.predict([state])[0]), 4)

    def update(self, games: list[ncaa.Game], plays: dict[str, list]) -> None:
        current = {}
        for g in games:
            old = self.games.get(g.id, {})
            # Fix the pregame view once a game starts and its starters are known,
            # so it can't drift.
            known = any(self.starters(g).values())
            if (g.state == "pre" or g.id not in self.pregame
                    or known and g.id not in self.lineup_known):
                self.pregame[g.id] = self.pregame_view(g)
            if known:
                self.lineup_known.add(g.id)
            view = self.pregame[g.id]
            row = asdict(g) | {"expected_margin": round(view.expected, 1),
                               "neutral": view.neutral, "home_win_prob": None,
                               "plays": old.get("plays", []),
                               "plays_final": old.get("plays_final", False)}
            # NCAA can correct earlier plays, so rescore the whole game.
            if plays.get(g.id):
                row["plays"] = self.score_plays(g, plays[g.id])
                row["plays_final"] = g.state == "post"
            # A "post" game with a level score was postponed or canceled.
            if g.state == "post":
                if g.home_score != g.away_score:
                    row["home_win_prob"] = float(g.home_score > g.away_score)
            elif row["plays"]:
                row["home_win_prob"] = row["plays"][-1]["home_win_prob"]
            elif g.seconds_left is not None:
                row["home_win_prob"] = self.from_scoreboard(g)
            else:
                log.warning("unreadable clock: %r %r", g.period, g.clock)
            current[g.id] = row
        self.games = current

    def read_lines(self, client: httpx.Client, started: set[frozenset] = frozenset()) -> None:
        """The pregame view for games that haven't started; the last one seen is
        kept. Close to tip-off that is Kalshi's price, before that or without a
        usable price the betting line."""
        r = client.get(f"{feeds.ESPN}{feeds.MEN}/scoreboard",
                       params={"groups": 50, "limit": 300})
        r.raise_for_status()
        names = self.bundle.matchup.espn
        waiting = [e for e in feeds.espn_games(r.json()) if e["state"] == "pre"]
        near = [e for e in waiting if e["start"] - time.time() < 1200]
        if near and time.time() - self.markets[0] > 20:
            try:
                self.markets = time.time(), feeds.open_markets(client, feeds.MEN)
            except (httpx.HTTPError, KeyError, ValueError):
                log.warning("no Kalshi prices")
        fresh = time.time() - self.markets[0] < 60
        for e in waiting:
            home, away = (names.get(e[s]["id"]) for s in ("home", "away"))
            if not home or not away or frozenset((home, away)) in started:
                continue
            line = feeds.listed_line(e, self.markets[1]) if e in near and fresh else None
            line = e["line"] if line is None else line
            if line is not None:
                self.lines[frozenset((home, away))] = home, line

    def needs_plays(self, g: ncaa.Game) -> bool:
        """Live games every poll, finished games until their plays are in."""
        done = self.games.get(g.id, {}).get("plays_final", False)
        return g.state == "in" or (g.state == "post" and not done)

    def poll(self, client: httpx.Client, pool: ThreadPoolExecutor) -> None:
        games = ncaa.fetch_scoreboard(client)
        try:
            self.read_lines(client, {frozenset((g.home, g.away)) for g in games
                                     if g.state != "pre"})
        except Exception:
            log.exception("no betting lines")

        def attempt(what, call, g):
            try:
                return call(client, g.id)
            except Exception:
                log.exception("no %s for game %s", what, g.id)

        def fetch(g):
            if g.id not in self.cities:
                city = attempt("city", ncaa.fetch_city, g)
                if city is not None:
                    self.cities[g.id] = city
            if not self.needs_plays(g):
                return g.id, []
            if not any(p[1] for p in self.boxes.get(g.id, {}).get("home", [])):
                self.boxes[g.id] = attempt("box score", ncaa.fetch_box, g) or {}
            raw = attempt("plays", ncaa.fetch_pbp, g)
            return g.id, ncaa.parse_plays(raw) if raw else []
        self.update(games, dict(pool.map(fetch, games)))

    async def run(self) -> None:
        with httpx.Client(timeout=10) as client, ThreadPoolExecutor(4) as pool:
            while True:
                try:
                    await asyncio.to_thread(self.poll, client, pool)
                    self.last_success = time.time()
                except Exception:
                    log.exception("poll failed")
                await asyncio.sleep(POLL_SECONDS)


tracker = Tracker(Bundle.load(os.getenv("MODEL_DIR", "models")),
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
            "trained_model": bool(tracker.bundle.model.boosters)}


@app.get("/games")
def games():
    return [{k: v for k, v in g.items() if k != "plays"}
            for g in tracker.games.values()]


@app.get("/games/{game_id}")
def game(game_id: str):
    if game_id not in tracker.games:
        raise HTTPException(404, "game not on today's scoreboard")
    return tracker.games[game_id]
