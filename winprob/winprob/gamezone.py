"""Older play-by-play from the public gamezoneR-data set (STATS GameZone).

    git clone --depth 1 https://github.com/JackLich10/gamezoneR-data

NCAA.com has little play-by-play for 2021-22 to 2023-24; this fills the gap,
mostly with games involving larger programs. Returned in the format of
ncaa.parse_plays().
"""
import csv
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from . import ncaa
from .lineups import Floor, key, production


@dataclass
class OldGame:
    season: int
    day: date
    home: str
    away: str
    home_score: int
    away_score: int
    neutral: bool
    plays: list
    id: int | None = None


def read_game(path: Path) -> OldGame | None:
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    plays = []
    for r in rows:
        if r["desc"].startswith("Starting Lineup"):
            plays.append([1, "20:00", 0, 0, r["event_team"] == r["home"], r["desc"]])
            continue
        if "NA" in (r["half_secs_remaining"], r["home_score"], r["away_score"]):
            continue
        left = int(float(r["half_secs_remaining"]))
        plays.append([int(r["half"]), f"{left // 60:02}:{left % 60:02}",
                      int(r["home_score"]), int(r["away_score"]),
                      {r["home"]: True, r["away"]: False}.get(r["event_team"]),
                      r["desc"]])
    if not plays or "End of the Game" not in plays[-1][5]:
        return None
    r = rows[0]
    return OldGame(int(r["season"][:4]), date.fromisoformat(r["date"]), r["home"],
                   r["away"], plays[-1][2], plays[-1][3], r["neutral"] == "1", plays)


def read_season(folder: Path, season: int) -> list[OldGame]:
    path = Path(folder) / f"data/play_by_play/{season}-{(season + 1) % 100:02}"
    return [g for g in map(read_game, sorted(path.glob("*.csv"))) if g]


ACTION = re.compile(
    r"^(?P<who>.+?) (?P<what>makes|misses|dunks|with an? (?:defensive|offensive) rebound"
    r"|with a turnover|steals|blocks)\b(?P<rest>.*)$")
ASSIST = re.compile(r"\. (.+?) with the assist\.?$")
FOUL = re.compile(r"foul committed by (.+?)\.?$", re.I)


def box_scores(plays: list) -> tuple[list, list]:
    """Home and away rows for lineups.Team.add(), rebuilt from the play-by-play.
    Stat order follows lineups.production()."""
    blank = dict.fromkeys("pts fga fgm fta ftm orb reb ast stl blk to pf".split(), 0)
    stats = {1: {}, -1: {}}
    seconds = {1: {}, -1: {}}
    floor, before = Floor(), None

    def add(side, name, **changes):
        row = stats[side].setdefault(key(name), dict(blank))
        for stat, n in changes.items():
            row[stat] += n

    for period, clock, _, _, by_home, text in plays:
        side = {True: 1, False: -1}.get(by_home, 0)
        left = ncaa.clock_seconds(clock) or 0
        if before and before[0] == period:
            for s in (1, -1):
                for n in floor.on[s]:
                    seconds[s][n] = seconds[s].get(n, 0) + max(0, before[1] - left)
        before = (period, left)
        floor.play(text, side)
        if not side:
            continue
        if m := FOUL.search(text):
            add(side, m[1], pf=1)
        elif m := ACTION.match(text):
            who, what, rest = m["who"], m["what"], m["rest"]
            made = what in ("makes", "dunks")
            if "free throw" in rest:
                add(side, who, fta=1, ftm=made, pts=made)
            elif made or what == "misses":
                add(side, who, fga=1, fgm=made,
                    pts=(3 if "3-point" in rest else 2) * made)
                if a := ASSIST.search(rest):
                    add(side, a[1], ast=1)
            elif "rebound" in what:
                add(side, who, reb=1, orb="offensive" in what)
            elif "turnover" in what:
                add(side, who, to=1)
            else:  # steals and blocks are listed under the other team
                add(-side, who, **{"stl" if what == "steals" else "blk": 1})
    return tuple(
        [[n, False, seconds[side].get(n, 0) / 60, production(*row.values()),
          row["ftm"], row["fta"]]
         for n in sorted(seconds[side].keys() | stats[side].keys())
         for row in [stats[side].get(n, blank)]] for side in (1, -1))
