"""Pregame adjustments on top of the team ratings.

Each is worked out from earlier games only (plus tonight's starters), as home
minus away. Their weights come from a regression in train.py.
"""
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from .lineups import key
from .strength import Pregame

EXTRAS = ["returning", "roster", "starters_out", "home_record", "travel",
          "conference", "back_to_back"]
BETWEEN = ["league_gap", "across"]  # see strength.Pregame; their weights come last
NEW_TEAM_GAMES = 8  # roster news fades as this season's results come in
REGULAR_MINUTES = 18
# Production a minute of a newcomer to the box score, and the minutes it counts for.
TYPICAL, STEADY = 0.25, 80


@dataclass
class Facts:
    """What the sources say about one game besides the score."""
    home: list = field(default_factory=list)  # [name, starter, minutes, production, ...]
    away: list = field(default_factory=list)
    luck: float = 0.0  # points of home margin that came from lucky shooting
    city: str = ""  # "City, ST"
    conference: bool = False
    leagues: tuple = ()  # home and away team's conference, as ESPN numbers them
    line: float | None = None  # points the home team was favored by at tip-off


def shooting_luck(home: dict, away: dict) -> float:
    """Points above what each side's threes and free throws usually bring, with
    part of it credited to skill. The shares did best on 2017-18 to 2024-25."""
    threes = lambda s: 3 * (s["three_made"] - 0.34 * s["three_taken"])
    frees = lambda s: s["ft_made"] - 0.715 * s["ft_taken"]
    return 0.3 * (threes(home) - threes(away)) + 0.5 * (frees(home) - frees(away))


def distance(a, b) -> float | None:
    """Kilometres between two (latitude, longitude) points."""
    if not a or not b:
        return None
    p, q, r, s = map(math.radians, (*a, *b))
    c = math.sin(p) * math.sin(r) + math.cos(p) * math.cos(r) * math.cos(q - s)
    return 6371 * math.acos(max(-1.0, min(1.0, c)))


class Matchup:
    def __init__(self, cities=None, places=None):
        self.cities: dict[str, str] = cities or {}  # each team's home city
        self.places: dict[str, tuple] = places or {}  # city to (lat, lon)
        self.conference: dict[str, str] = {}
        self.espn: dict[str, str] = {}  # ESPN's team id to the name used here
        # Rating margin, home court, EXTRAS, then BETWEEN.
        self.weights = [1.0, 3.3] + [0.0] * (len(EXTRAS) + len(BETWEEN))
        self.edge = defaultdict(lambda: [0.0, 0])  # home results beyond expected
        self.last_season: dict = {}  # {team: {player: [minutes, production]}}
        self.moved: dict = {}  # the same, by player alone
        self.lower: dict = {}  # {season: the same, for Division II}: transfers.py
        self.season = None
        self.new_season(None)

    def new_season(self, season) -> None:
        self.last_season = {t: dict(p) for t, p in getattr(self, "players", {}).items()}
        self.season = season
        self._list_moved()
        self.players = defaultdict(dict)
        self.games = Counter()
        self.last_day: dict[str, date] = {}
        self.starts = defaultdict(dict)  # {team: {player: game numbers started}}
        self.played = defaultdict(dict)  # {team: {player: game numbers played}}

    def _list_moved(self) -> None:
        # A player who was in Division I is never taken for a Division II namesake.
        below = self.lower.get(str(self.season - 1), {}) if self.season else {}
        self.moved = below | {n: v for p in self.last_season.values() for n, v in p.items()}

    def _available(self, team: str, starters) -> float:
        """How much tonight's likely lineup is worth against the one behind the
        team's results so far, in production a game above its own bench. Below
        zero when a star is newly out, above when one is back."""
        games, players = self.games[team], self.players[team]
        tonight = {key(n) for n in starters}
        if games < 4 or len(tonight) != 5 or len(tonight & set(players)) < 3:
            return 0.0
        rate = {n: (made + TYPICAL * STEADY) / (minutes + STEADY)
                for n, (minutes, made) in players.items()}
        bench = sorted(players, key=lambda n: -players[n][0])[5:9]
        spare = (sum(rate[n] * (players[n][0] + 1) for n in bench)
                 / sum(players[n][0] + 1 for n in bench)) if bench else TYPICAL
        total = 0.0
        for n, (minutes, _) in players.items():
            seen = self.played[team].get(n, [])
            if len(seen) < 3 or minutes < 10 * len(seen):
                continue
            missed = games - 1 - seen[-1]  # in a row, up to now
            if missed > 12 and n not in tonight:
                continue  # gone long enough for the rating to know
            if n in tonight:
                plays = 1.0
            elif missed:
                plays = 0.0
            else:  # a usual starter who isn't starting is mostly out
                usual = len(self.starts[team].get(n, [])) > 0.6 * len(seen)
                plays = 0.35 if usual else 1.0
            total += (rate[n] - spare) * minutes / len(seen) * (plays - len(seen) / games)
        return total

    def available(self, home: str, away: str, home_starters=(), away_starters=()) -> float:
        return self._available(home, home_starters) - self._available(away, away_starters)

    def _team(self, team: str, day: date, starters: list) -> list:
        fade = math.exp(-self.games[team] / NEW_TEAM_GAMES)
        before = self.last_season.get(team, {})
        roster = set(self.players[team])  # everyone who has played so far
        returning = brought = 0.0
        if before and roster:
            total = sum(p[0] for p in before.values())
            returning = 10 * fade * (sum(before[n][0] for n in roster if n in before)
                                     / total - 0.55)
        if self.moved and roster:
            brought = fade * sum((before.get(n) or self.moved.get(n) or (0, 0))[1]
                                 for n in roster) / 300
        out = 0.0
        played, tonight = self.games[team], {key(n) for n in starters}
        regulars = [n for n, starts in self.starts[team].items()
                    if sum(g >= played - 3 for g in starts) >= 2
                    and self.players[team][n][0] > REGULAR_MINUTES * played]
        # Two sources can spell names differently, so require most to match.
        if played >= 4 and len(tonight & set(self.players[team])) >= 4:
            out = sum(self.players[team][n][0] / played / 40
                      for n in regulars if n not in tonight)
        rest = (day - self.last_day[team]).days if team in self.last_day else 9
        return [returning, brought, out, float(rest <= 1)]

    def extras(self, home: str, away: str, day: date, neutral: bool, city: str = "",
               home_starters=(), away_starters=(),
               conference: bool | None = None) -> list[float]:
        h = self._team(home, day, home_starters)
        a = self._team(away, day, away_starters)
        record = 0.0
        if not neutral:
            for k in (home, "at " + away):
                total, n = self.edge[k] if k in self.edge else (0.0, 0)
                record += total / (n + 30)
        spot = self.places.get(city or ("" if neutral else self.cities.get(home, "")))
        far = [distance(self.places.get(self.cities.get(t, "")), spot)
               for t in (home, away)]
        travel = (0.0 if None in far else
                  math.log1p(far[1] / 200) - math.log1p(far[0] / 200))
        if conference is None:
            c = self.conference.get(home)
            conference = bool(c) and c == self.conference.get(away)
        return [h[0] - a[0], h[1] - a[1], h[2] - a[2], record, travel,
                float(conference and not neutral), h[3] - a[3]]

    def adjust(self, view: Pregame, extras: list[float]) -> None:
        w, base, at_home = self.weights, view.expected - view.edge, float(not view.neutral)
        view.edge = w[1] * at_home
        view.expected = (w[0] * base + view.edge + float(np.dot(w[2:-2], extras))
                         + w[-2] * view.league_gap + w[-1] * view.across)

    def record(self, home, away, day, neutral, facts: Facts, surprise: float) -> None:
        """surprise: home margin beyond the rating's expectation."""
        if not neutral:
            for k in (home, "at " + away):
                self.edge[k][0] += max(-25.0, min(25.0, surprise))
                self.edge[k][1] += 1
        for team, box in ((home, facts.home), (away, facts.away)):
            self.last_day[team] = day
            if not any(p[2] for p in box):
                continue  # no box score: not a game its players missed
            for name, starter, minutes, production, *_ in box:
                if not minutes:
                    continue
                p = self.players[team].setdefault(key(name), [0.0, 0.0])
                p[0] += minutes
                p[1] += production
                self.played[team].setdefault(key(name), []).append(self.games[team])
                if starter:
                    self.starts[team].setdefault(key(name), []).append(self.games[team])
            self.games[team] += 1

    def to_dict(self) -> dict:
        short = lambda d: {t: {n: [round(v[0]), round(v[1], 1)] for n, v in p.items()}
                           for t, p in d.items()}
        return {"cities": self.cities, "places": self.places,
                "conference": self.conference, "espn": self.espn,
                "weights": self.weights, "season": self.season,
                "edge": {k: [round(v[0], 1), v[1]] for k, v in self.edge.items()},
                "lower": {y: p for y, p in self.lower.items()
                          if self.season and y == str(self.season - 1)},
                "last_season": short(self.last_season), "players": short(self.players),
                "games": self.games, "starts": self.starts, "played": self.played,
                "last_day": {t: str(d) for t, d in self.last_day.items()}}

    @classmethod
    def from_dict(cls, d: dict) -> "Matchup":
        m = cls(d["cities"], d["places"])
        m.conference, m.season, m.last_season = d["conference"], d["season"], d["last_season"]
        m.weights, m.espn = d["weights"], d.get("espn", {})
        if len(m.weights) == 2 + len(EXTRAS):  # saved before BETWEEN
            m.weights = m.weights + [0.0] * len(BETWEEN)
        m.lower = d.get("lower", {})
        m._list_moved()
        m.edge.update(d["edge"])
        m.players.update(d["players"])
        m.starts.update(d["starts"])
        m.played.update(d.get("played", {}))
        m.games.update(d["games"])
        m.last_day = {t: date.fromisoformat(v) for t, v in d["last_day"].items()}
        return m


def walk(results: list, facts: list, views: list, matchup: Matchup) -> np.ndarray:
    """One row per result: rating margin, home court, EXTRAS, then BETWEEN. Uses only
    what was known before each game, and leaves `matchup` ready for the next."""
    rows = []
    for r, f, v in zip(results, facts, views):
        if r.season != matchup.season:
            matchup.new_season(r.season)
        starters = [[p[0] for p in box if p[1]] for box in (f.home, f.away)]
        rows.append([v.expected - v.edge, float(not r.neutral)] + matchup.extras(
            r.home, r.away, r.day, r.neutral, f.city, *starters, f.conference)
            + [v.league_gap, v.across])
        matchup.record(r.home, r.away, r.day, r.neutral, f,
                       r.home_score - r.away_score - v.expected)
    return np.array(rows)


def fit_weights(rows: np.ndarray, results: list, use: np.ndarray) -> list[float]:
    margin = np.array([r.home_score - r.away_score for r in results], float)
    solved = np.linalg.lstsq(rows[use], np.clip(margin[use], -40, 40), rcond=None)[0]
    return [round(float(w), 4) for w in solved]
