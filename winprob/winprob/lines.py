"""Downloads closing betting lines for past games from ESPN's odds feed.

    python -m winprob.lines --espn ../../espn     # adds to lines.jsonl there

The season files have a spread column, but it is empty for 2023-24 and 2024-25
and sometimes has the wrong team favored before that. This takes the median of
every sportsbook's closing line, and never a line set during the game.
"""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from . import espn
from .feeds import CORE, MEN, betting_line

PER_SECOND = 9


def load(folder: Path) -> dict[int, float]:
    """{ESPN game id: points the home team was favored by}"""
    path = Path(folder) / "lines.jsonl"
    if not path.exists():
        return {}
    rows = map(json.loads, path.read_text().splitlines())
    return {game: line for game, line in rows if line is not None}


def download(folder: Path, seasons: range) -> None:
    path = Path(folder) / "lines.jsonl"
    have = {json.loads(r)[0] for r in path.read_text().splitlines()} if path.exists() else set()
    wanted = [g.id for s in seasons for g in espn.schedule(folder, s) if g.id not in have]
    lock, turn = threading.Lock(), [time.time()]
    with httpx.Client(timeout=20) as client, path.open("a") as out:
        def fetch(game: int) -> None:
            with lock:
                turn[0] = at = max(time.time(), turn[0] + 1 / PER_SECOND)
            time.sleep(max(0.0, at - time.time()))
            try:
                r = client.get(f"{CORE}{MEN}/events/{game}/competitions/{game}/odds")
                if r.status_code != 404:
                    r.raise_for_status()
                items = r.json().get("items") if r.status_code == 200 else []
            except (httpx.HTTPError, ValueError):
                return  # asked again next time
            line = betting_line(items, closing=True)
            with lock:  # before 2023-24 only the final number is kept
                out.write(json.dumps([game, betting_line(items) if line is None else line]) + "\n")
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(fetch, wanted))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--espn", type=Path, required=True)
    args.add_argument("--first", type=int, default=espn.FIRST)
    args.add_argument("--last", type=int, required=True)
    a = args.parse_args()
    download(a.espn, range(a.first, a.last + 1))
    print(len(load(a.espn)), "lines")
