"""Bring the team ratings and player usage up to yesterday, without retraining.

    python -m winprob.refresh --espn ../../espn

Run it on game days before the service starts. Scores and box scores come from
NCAA.com. ESPN's season files are used where they already cover a game; they run
about a day behind, so the newest games use NCAA.com's box score instead.
"""
import argparse
import json
import os
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

from . import dataset, download, ncaa, transfers
from .lineups import Team, box_rows
from .matchup import Matchup, walk
from .strength import Result, rate, rate_lower


SEASON_START = 6  # games on a division's scoreboard before a team counts as in it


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


def all_divisions(results: list, ids: list, cache: Path, until: date) -> tuple[list, dict]:
    """Every division's results since NCAA.com's first season here, and each
    team's division: the scoreboard that lists most of its games."""
    seasons = list(range(dataset.NCAA_FIRST, results[-1].season + 1))
    known = set(ids)
    listed = download.download_lower(seasons, cache, until)
    out = [r for r in results if r.season in seasons] + [
        Result(s, day, g.home, g.away, g.home_score, g.away_score, False)
        for s, day, g in listed if g.id not in known]
    out.sort(key=lambda r: r.day)
    top = dataset.division_one(results)
    boards: dict[tuple, Counter] = defaultdict(Counter)
    for division in (2, 3):
        for season in seasons:
            for day in download.season_dates(season, until):
                for g in download.day_games(None, day, cache, division):
                    for t in (g.home, g.away):
                        boards[season, t][division] += 1
    division = {}
    for season in seasons:  # early on, a team is still where it was last season
        division |= {(season, t): d for (s, t), d in division.items() if s == season - 1}
        division |= {(s, t): c.most_common(1)[0][0] for (s, t), c in boards.items()
                     if s == season and c.most_common(1)[0][1] >= SEASON_START}
        division |= {(s, t): 1 for s, t in top if s == season}
    return out, division


def refresh(first: int, cache: Path, espn: Path, until: date, weights: list,
            lower_players: dict | None = None) -> dict:
    """What models/teams.json holds, using results up to and including `until`."""
    results, ids, cities = dataset.load_history(first, cache, espn, until)
    boxes = download.load_extra(cache, "boxes")
    facts, matchup = dataset.load_facts(espn, results, cities)
    matchup.lower = lower_players or {}
    season = results[-1].season
    now = next(i for i, r in enumerate(results) if r.season == season)
    print(len(results), "results through", results[-1].day, "|",
          fill_boxes(facts[now:], ids[now:], boxes), "box scores from NCAA.com only")
    views, strength = rate(results, leagues=dataset.leagues(results, facts))
    walk(results, facts, views, matchup)
    matchup.weights = weights
    everyone, division = all_divisions(results, ids, cache, until)
    lower = rate_lower(everyone, division, {t: v for t, v in strength.margin.items()
                                            if division.get((season, t)) == 1})
    strength.margin |= lower
    print("rated", len(lower), "teams outside Division I")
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
    new = refresh(info["seasons"][0], a.cache, a.espn, a.until, saved["matchup"]["weights"],
                  transfers.load(a.models))
    # Names learned from ESPN's older games may be missing from today's files.
    new["matchup"]["espn"] = saved["matchup"].get("espn", {}) | new["matchup"]["espn"]
    out = a.out or a.models
    out.mkdir(parents=True, exist_ok=True)
    replace(out / "teams.json", new)
    replace(out / "model.json", info | {"ratings_through": str(a.until)}, indent=1)


if __name__ == "__main__":
    main()
