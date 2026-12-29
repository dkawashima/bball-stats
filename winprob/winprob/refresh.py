"""Bring the team ratings and player usage up to yesterday, without retraining.

    python -m winprob.refresh --espn ../../espn

Run it on game days before the service starts. Scores and box scores come from
NCAA.com. ESPN's season files are used where they already cover a game; they run
about a day behind, so the newest games use NCAA.com's box score instead.
"""
import argparse
import json
import os
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

from . import dataset, download, ncaa
from .lineups import Team, box_rows
from .matchup import Matchup, walk
from .strength import rate


def fill_boxes(facts: list, ids: list, boxes: dict) -> int:
    """Use NCAA.com's box score for this season's games ESPN's files lack."""
    filled = 0
    for f, game_id in zip(facts, ids):
        if f.home or f.away or not any((boxes.get(game_id) or {}).values()):
            continue
        rows = {side: box_rows(r) for side, r in boxes[game_id].items()}
        f.home, f.away = rows.get("home", []), rows.get("away", [])
        filled += 1
    return filled


def player_usage(results: list, ids: list, boxes: dict) -> dict[str, Team]:
    """This season's usage after the last result, as dataset.load_games() has it."""
    teams, season = defaultdict(Team), None
    for r, game_id in zip(results, ids):
        if r.season != season:
            teams, season = dataset.next_season(teams), r.season
        box = {side: box_rows(rows) for side, rows in boxes.get(game_id, {}).items()}
        if box:
            teams[r.home].add(box["home"])
            teams[r.away].add(box["away"])
    return teams


def refresh(first: int, cache: Path, espn: Path, until: date, weights: list) -> dict:
    """What models/teams.json holds, using results up to and including `until`."""
    results, ids, cities = dataset.load_history(first, cache, espn, until)
    boxes = download.load_extra(cache, "boxes")
    facts, matchup = dataset.load_facts(espn, results, cities)
    season = results[-1].season
    now = next(i for i, r in enumerate(results) if r.season == season)
    print(len(results), "results through", results[-1].day, "|",
          fill_boxes(facts[now:], ids[now:], boxes), "box scores from NCAA.com only")
    views, strength = rate(results)
    walk(results, facts, views, matchup)
    matchup.weights = weights
    teams = player_usage(results, ids, boxes)
    return {"strength": strength.to_dict(), "matchup": matchup.to_dict(),
            "players": {t: team.to_list() for t, team in sorted(teams.items())}}


def replace(path: Path, value: dict, **style) -> None:
    """All or nothing, so a reader never sees half a file."""
    part = path.with_suffix(".part")
    part.write_text(json.dumps(value, **style))
    os.replace(part, path)


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--espn", type=Path, required=True, help="folder of ESPN season files")
    args.add_argument("--cache", type=Path, default=Path("data"))
    args.add_argument("--models", type=Path, default=Path("models"))
    args.add_argument("--out", type=Path, help="write here instead of --models")
    args.add_argument("--until", type=date.fromisoformat,
                      default=ncaa.game_day() - timedelta(days=1))
    a = args.parse_args()
    season = a.until.year - (a.until.month < 7)
    for kind in ("cities", "boxes"):
        download.download_extra(kind, [season], a.cache, a.until)
    info = json.loads((a.models / "model.json").read_text())
    saved = json.loads((a.models / "teams.json").read_text())
    new = refresh(info["seasons"][0], a.cache, a.espn, a.until, saved["matchup"]["weights"])
    # Names learned from ESPN's older games may be missing from today's files.
    new["matchup"]["espn"] = saved["matchup"].get("espn", {}) | new["matchup"]["espn"]
    out = a.out or a.models
    out.mkdir(parents=True, exist_ok=True)
    replace(out / "teams.json", new)
    replace(out / "model.json", info | {"ratings_through": str(a.until)}, indent=1)


if __name__ == "__main__":
    main()
