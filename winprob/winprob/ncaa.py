"""NCAA.com's data feed (the GraphQL service behind its scoreboard and game
pages). It is undocumented, so everything that knows its shape lives here."""
import json
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx

URL = "https://sdataprod.ncaa.com/"
# Persisted query ids copied from ncaa.com's page source. If requests start
# failing after an NCAA site update, copy the new ids from a game page.
QUERIES = {
    "GetContests_web":
        "4bcb5e6432fa9da365c0c19af01b1f9015cc7eb5c21e7af2dba308784a166df7",
    "NCAA_GetGamecenterPbpBasketballById_web":
        "6b1232714a3598954c5bacabc0f81570e16d6ee017c9a6b93b601a3d40dafb98",
}
OVERTIME = 5 * 60


@dataclass
class Game:
    id: str
    home: str
    away: str
    home_score: int
    away_score: int
    state: str  # "pre", "in" or "post"
    period: str
    clock: str
    seconds_left: float | None  # None if the period or clock is unreadable


def clock_seconds(clock: str) -> float | None:
    match = re.fullmatch(r"(\d*):?(\d+(?:\.\d+)?)", clock.strip())
    if not match:
        return None
    return int(match[1] or 0) * 60 + float(match[2])


def period_seconds_left(number: int, clock: str) -> float | None:
    """Time left in regulation, or in the current overtime."""
    left = clock_seconds(clock)
    if left is None:
        return None
    return left + 1200 if number == 1 else left


def seconds_left(state: str, period: str, clock: str) -> float | None:
    """Reads the scoreboard's text period. The live spellings are assumed: only
    pre-game and final responses have been observed."""
    if state == "pre":
        return 2400.0
    if state == "post":
        return 0.0
    text = period.upper()
    if "HALF" in text and not text.startswith(("1", "2")):
        return 1200.0  # halftime
    if "OT" in text:
        return clock_seconds(clock or "0:00")
    if text.startswith(("1", "2")):
        return period_seconds_left(int(text[0]), clock)
    return None


def parse_scoreboard(data: dict) -> list[Game]:
    games = []
    for c in data["data"]["contests"]:
        teams = {t["isHome"]: t for t in c["teams"]}
        state = {"P": "pre", "F": "post"}.get(c["gameState"], "in")
        period, clock = c.get("currentPeriod") or "", c.get("contestClock") or ""
        games.append(Game(
            id=str(c["contestId"]),
            home=teams[True]["nameShort"],
            away=teams[False]["nameShort"],
            home_score=int(teams[True].get("score") or 0),
            away_score=int(teams[False].get("score") or 0),
            state=state,
            period=period,
            clock=clock,
            seconds_left=seconds_left(state, period, clock),
        ))
    return games


def parse_plays(data: dict) -> list[list]:
    """[period, clock, home score, away score, by home team, text] per play."""
    pbp = data["data"]["playbyplay"] or {}
    return [[per["periodNumber"], play["clock"],
             play["homeScore"], play["visitorScore"],
             play.get("isHome"), play.get("eventDescription") or ""]
            for per in pbp.get("periods") or []
            for play in per["playbyplayStats"]]


def query(client: httpx.Client, name: str, variables: dict) -> dict:
    extensions = {"persistedQuery": {"version": 1, "sha256Hash": QUERIES[name]}}
    # NCAA's server rejects JSON containing spaces.
    compact = lambda value: json.dumps(value, separators=(",", ":"))
    response = client.get(URL, params={
        "meta": name,
        "extensions": compact(extensions),
        "variables": compact(variables),
    })
    response.raise_for_status()
    data = response.json()
    if data.get("errors") or not data.get("data"):
        raise RuntimeError(f"{name} failed: {data.get('errors')}")
    return data


def game_day() -> date:
    """Today's US Eastern date, rolling over at 6am so late games stay listed."""
    return (datetime.now(ZoneInfo("America/New_York")) - timedelta(hours=6)).date()


def fetch_scoreboard(client: httpx.Client, day: date | None = None) -> list[Game]:
    day = day or game_day()
    return parse_scoreboard(query(client, "GetContests_web", {
        "sportCode": "MBB", "division": 1,
        # Seasons are labeled by the year they start in.
        "seasonYear": day.year if day.month >= 8 else day.year - 1,
        "contestDate": day.strftime("%m/%d/%Y"),
    }))


def fetch_pbp(client: httpx.Client, game_id: str) -> dict:
    return query(client, "NCAA_GetGamecenterPbpBasketballById_web",
                 {"contestId": game_id, "staticTestEnv": None})
