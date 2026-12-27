"""Cache final scores and play-by-play. Safe to stop and rerun.

One cache/days/YYYY-MM-DD.json per date, one cache/plays/<id>.json.gz per game.
"""
import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

import httpx

from . import ncaa

WORKERS = 8  # keep the load on NCAA's servers modest


def season_dates(season: int, until: date) -> list[date]:
    """November 1 to April 10 of the season that starts in `season`."""
    day, end = date(season, 11, 1), min(date(season + 1, 4, 10), until)
    days = []
    while day <= end:
        days.append(day)
        day += timedelta(days=1)
    return days


def retry(call):
    for attempt in range(4):
        try:
            return call()
        except (httpx.HTTPError, RuntimeError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def day_games(client: httpx.Client, day: date, cache: Path) -> list[ncaa.Game]:
    path = cache / "days" / f"{day}.json"
    if not path.exists():
        games = retry(lambda: ncaa.fetch_scoreboard(client, day))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([asdict(g) for g in games
                                    if g.state == "post"]))
    return [ncaa.Game(**g) for g in json.loads(path.read_text())]


def plays_path(cache: Path, game_id: str) -> Path:
    return cache / "plays" / f"{game_id}.json.gz"


def save_plays(client: httpx.Client, game_id: str, cache: Path) -> bool:
    path = plays_path(cache, game_id)
    if path.exists():
        return True
    try:
        plays = retry(lambda: ncaa.parse_plays(ncaa.fetch_pbp(client, game_id)))
    except (httpx.HTTPError, RuntimeError, ValueError, KeyError, TypeError) as e:
        print("skipping", game_id, str(e)[:100], flush=True)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_bytes(gzip.compress(json.dumps(plays).encode()))
    part.rename(path)
    return True


def save_day(client: httpx.Client, pool: ThreadPoolExecutor,
             games: list[ncaa.Game], cache: Path) -> None:
    """NCAA has no play-by-play for many older dates: sample before fetching."""
    save = lambda g: save_plays(client, g.id, cache)
    sample = games[::max(1, len(games) // 8)]
    list(pool.map(save, sample))
    if any(load_plays(cache, g.id) for g in sample):
        list(pool.map(save, games))


def load_plays(cache: Path, game_id: str) -> list:
    path = plays_path(cache, game_id)
    if not path.exists():
        return []
    return json.loads(gzip.decompress(path.read_bytes()))


def download(seasons: list[int], cache: Path, until: date,
             plays: bool = True) -> list[tuple[int, date, ncaa.Game]]:
    """Every finished game as (season, date, game), in date order."""
    found, seen = [], set()
    with httpx.Client(timeout=30) as client, ThreadPoolExecutor(WORKERS) as pool:
        for season in seasons:
            for day in season_dates(season, until):
                games = [g for g in day_games(client, day, cache)
                         if g.id not in seen and g.home_score != g.away_score]
                seen.update(g.id for g in games)
                if plays:
                    save_day(client, pool, games, cache)
                found += [(season, day, g) for g in games]
                if day.day == 1:
                    print(day, len(found), "games", flush=True)
    return found


if __name__ == "__main__":
    # python -m winprob.download 2025 2024 ...   (in the order given)
    import sys
    download([int(s) for s in sys.argv[1:]], Path("data"),
             ncaa.game_day() - timedelta(days=1))
