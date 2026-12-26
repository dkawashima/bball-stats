"""ESPN's public JSON feed. It is undocumented and can change without notice,
so everything that knows its shape lives in this file."""
from dataclasses import dataclass

import httpx

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"


@dataclass
class Game:
    id: str
    home: str
    away: str
    home_score: int
    away_score: int
    state: str  # "pre", "in" or "post"
    period: int
    clock: str
    spread: float | None


def seconds_left(period: int, clock: str) -> float:
    """Time left in regulation, or in the current overtime."""
    if period == 0:
        return 2400.0
    minutes, _, seconds = clock.rpartition(":")
    left = int(minutes or 0) * 60 + float(seconds)
    return left + 1200 if period == 1 else left


def parse_scoreboard(data: dict) -> list[Game]:
    games = []
    for event in data.get("events", []):
        comp = event["competitions"][0]
        teams = {c["homeAway"]: c for c in comp["competitors"]}
        status = event["status"]
        odds = (comp.get("odds") or [{}])[0] or {}
        games.append(Game(
            id=event["id"],
            home=teams["home"]["team"]["displayName"],
            away=teams["away"]["team"]["displayName"],
            home_score=int(teams["home"].get("score") or 0),
            away_score=int(teams["away"].get("score") or 0),
            state=status["type"]["state"],
            period=status.get("period", 0),
            clock=status.get("displayClock", "0:00"),
            spread=odds.get("spread"),
        ))
    return games


def fetch_scoreboard(client: httpx.Client, date: str | None = None) -> list[Game]:
    """date is YYYYMMDD. groups=50 asks for all of Division I, not just ranked."""
    params = {"groups": "50", "limit": "500"}
    if date:
        params["dates"] = date
    response = client.get(f"{BASE}/scoreboard", params=params)
    response.raise_for_status()
    return parse_scoreboard(response.json())


def fetch_summary(client: httpx.Client, game_id: str) -> dict:
    response = client.get(f"{BASE}/summary", params={"event": game_id})
    response.raise_for_status()
    return response.json()
