"""Pregame strength from CSV files made from KenPom or Evan Miya data.

Files named pregame*.csv hold win probabilities for single games, with columns
date,home,away,home_win_prob (0-1 or a percentage). They win over ratings.

Every other file needs a team column and a rating column (points per 100 possessions,
such as KenPom's AdjEM). The date the ratings were current comes from a date
column, or from a YYYY-MM-DD in the file name. An optional aliases.csv with
columns ncaa,rating maps names that differ between the two sources.
"""
import csv
import re
from bisect import bisect_left
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import NormalDist

HOME_EDGE = 3.0  # assumed home-court advantage in points
MARGIN_SD = 11.0  # assumed SD of a full game's margin around expectation
PER_GAME = 0.7  # about 70 possessions a game
TEAM_COLUMNS = ("team", "teamname")
RATING_COLUMNS = ("rating", "adjem", "relative_rating", "relative rating")


def normalize(name: str) -> str:
    name = re.sub(r"\bst\.?(?=$| \()", "state", name.lower())  # "Ohio St."
    return re.sub(r"[^a-z0-9]", "", name)


class Ratings:
    def __init__(self, folder: str | Path | None = None):
        self.history: dict[str, list[tuple[date, float]]] = defaultdict(list)
        self.aliases: dict[str, str] = {}
        self.pregame: dict[tuple[date, str, str], float] = {}
        self.unmatched: set[str] = set()
        for path in sorted(Path(folder).glob("*.csv")) if folder else []:
            self._read(path)
        for rows in self.history.values():
            rows.sort()

    def _read(self, path: Path) -> None:
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = [{k.strip().lower(): v for k, v in row.items() if k}
                    for row in csv.DictReader(f)]
        if path.name == "aliases.csv":
            self.aliases = {normalize(r["ncaa"]): normalize(r["rating"])
                            for r in rows}
            return
        if path.name.startswith("pregame"):
            for r in rows:
                text = r["home_win_prob"].strip()
                p = float(text.rstrip("%"))
                if text.endswith("%") or p > 1:
                    p /= 100
                key = (date.fromisoformat(r["date"][:10]),
                       normalize(r["home"]), normalize(r["away"]))
                self.pregame[key] = min(max(p, 0.001), 0.999)
            return
        in_name = re.search(r"\d{4}-\d{2}-\d{2}", path.name)
        for row in rows:
            team = next((row[c] for c in TEAM_COLUMNS if c in row), None)
            rating = next((row[c] for c in RATING_COLUMNS if c in row), None)
            day = row.get("date") or (in_name and in_name[0])
            if team is None or rating is None or not day:
                raise ValueError(f"{path.name}: need team, rating and date")
            self.history[normalize(team)].append(
                (date.fromisoformat(day[:10]), float(rating)))

    def _name(self, team: str) -> str:
        key = normalize(team)
        return self.aliases.get(key, key)

    def _pregame_prob(self, home: str, away: str, day: date) -> float | None:
        # aliases.csv maps NCAA names to the names used in the CSV files.
        h, a = self._name(home), self._name(away)
        if (day, h, a) in self.pregame:
            return self.pregame[day, h, a]
        if (day, a, h) in self.pregame:  # listed the other way round
            return 1 - self.pregame[day, a, h]
        return None

    def get(self, team: str, day: date) -> float | None:
        """Latest rating dated before the game, so it can't include its result."""
        rows = self.history.get(self._name(team), [])
        i = bisect_left(rows, (day,))
        if i:
            return rows[i - 1][1]
        if self.history:
            self.unmatched.add(team)
        return None

    def expected_margin(self, home: str, away: str, day: date,
                        fallback: float = HOME_EDGE) -> float:
        """Home points minus away points expected before tip-off."""
        p = self._pregame_prob(home, away, day)
        if p is not None:
            # The margin that gives this probability at tip-off.
            return MARGIN_SD * NormalDist().inv_cdf(p)
        a, b = self.get(home, day), self.get(away, day)
        if a is None or b is None:
            return fallback
        return HOME_EDGE + PER_GAME * (a - b)
