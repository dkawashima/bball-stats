"""What Division II players did last season, for the ones who moved up to Division I.

    python -m winprob.transfers --season 2026

Run it once, after a season ends (2026 means 2026-27); it takes about half an hour.
It adds that season to models/lower_players.json, which training and the daily
refresh read. Division III is left out: too few of its players move up to say
anything about them.
"""
import argparse
import json
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

import httpx

from . import download, ncaa
from .lineups import key, production

FILE = "lower_players.json"
LEAST_MINUTES = 200  # in the season, to be worth knowing
SHORTEST = 7  # letters in a name; shorter ones too often belong to someone else


def totals(games) -> dict[str, list]:
    """{player: [minutes, production]}. games: {team: box score rows} for each game.
    A name used on two teams is left out, since either could be the one who moved."""
    teams = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    for game in games:
        for team, rows in game.items():
            for name, _, minutes, *stats in rows:
                if minutes:
                    p = teams[key(name)][team]
                    p[0] += minutes
                    p[1] += production(*stats)
    out = {}
    for name, by_team in sorted(teams.items()):
        regular = [p for p in by_team.values() if p[0] >= LEAST_MINUTES]
        if len(regular) == 1 and len(name) >= SHORTEST:
            out[name] = [round(regular[0][0]), round(regular[0][1], 1)]
    return out


def load(models: Path) -> dict[str, dict]:
    """{season: totals()}, or nothing if the file isn't there."""
    path = Path(models) / FILE
    return json.loads(path.read_text()) if path.exists() else {}


def fetch(season: int, cache: Path, pause: float = 0.2):
    """Every Division II box score of a finished season."""
    with httpx.Client(timeout=20) as client:
        for day in download.season_dates(season, date(season + 1, 4, 15)):
            for g in download.day_games(client, day, cache, 2):
                time.sleep(pause)
                try:
                    box = ncaa.fetch_box(client, g.id)
                except (httpx.HTTPError, ValueError, KeyError):
                    continue  # a few games have none
                yield {g.home: box.get("home") or [], g.away: box.get("away") or []}


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--season", type=int, required=True)
    args.add_argument("--cache", type=Path, default=Path("data"))
    args.add_argument("--models", type=Path, default=Path("models"))
    a = args.parse_args()
    new = totals(fetch(a.season, a.cache))
    print(len(new), "Division II players in", a.season)
    if new:
        (a.models / FILE).write_text(json.dumps(load(a.models) | {str(a.season): new}))


if __name__ == "__main__":
    main()
