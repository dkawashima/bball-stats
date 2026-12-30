"""Team ratings from final scores, refit before every day's games.

A ridge regression explains each result as home rating - away rating + home
court. Ratings are pulled toward last season's, so early-season numbers are
sensible, and recent games count more. Games against teams outside Division I say
less, so they count less. A second regression rates how many
points a team's games produce (pace), which sets how fast leads can change.
"""
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date

import numpy as np

SEASON_GAMES = 15  # a team listed this often in some season is Division I


# Points of margin the closing line leaves out for each point of production missing.
# Measured on 2018-19 to 2022-23.
MISSING = 0.14


@dataclass
class Settings:
    ridge: float = 3.0  # weight of the prior, in games
    carry: float = 0.9  # share of last season's rating kept
    half_life: float = 100.0  # days until a result counts half
    cap: float = 36.0  # bigger margins are trimmed to this
    home_edge: float = 3.3  # points; zero on neutral courts
    outsider: float = -30.0  # starting rating for non-Division I teams
    average_total: float = 145.0
    outside_weight: float = 0.3  # of a game against a team outside Division I


@dataclass
class Result:
    season: int
    day: date
    home: str
    away: str
    home_score: int
    away_score: int
    neutral: bool
    luck: float = 0.0  # points of margin from lucky shooting


@dataclass
class Pregame:
    expected: float  # home margin
    total: float  # combined points
    doubt: float  # uncertainty of the rating gap, in games^-0.5
    neutral: bool
    edge: float = 0.0  # home court included in expected, before any swap
    day: int = 75  # days since November 1
    rating: float | None = None  # our own margin, when expected is a betting line or price
    available: float = 0.0  # tonight's lineup against the usual one, from matchup.available()
    # Between leagues only, else 0. Margins there run past what the ratings say.
    league_gap: float = 0.0  # average rating of the home team's league less the visitor's
    across: float = 0.0  # the two teams' own rating gap

    def swap(self) -> "Pregame":
        """The same matchup when a source lists the teams the other way round,
        which happens on neutral courts: no home court for either."""
        lined = self.rating is not None  # a line has no separate home court part
        return Pregame(-self.expected if lined else self.edge - self.expected, self.total, self.doubt, True,
                       day=self.day,
                       rating=self.edge - self.rating if lined else None,
                       available=-self.available,
                       league_gap=-self.league_gap, across=-self.across)

    def use_line(self, line: float) -> None:
        """Take the market's view, and remember how far ours was from it. The
        market is short on stars who are out, so add part of what they're worth."""
        if self.rating is None:
            self.rating = self.expected
        self.expected = line + MISSING * self.available


class Strength:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or Settings()
        self.margin: dict[str, float] = {}
        self.pace: dict[str, float] = {}
        self.doubt: dict[str, float] = {}
        self.league: dict[str, str] = {}  # each Division I team's conference
        self._averages: tuple | None = None

    def league_average(self, league: str) -> float:
        if self._averages is None or self._averages[0] is not self.margin:
            groups: dict[str, list] = {}
            for t, c in self.league.items():
                if t in self.margin:
                    groups.setdefault(c, []).append(self.margin[t])
            self._averages = self.margin, {c: sum(v) / len(v) for c, v in groups.items()}
        return self._averages[1].get(league, 0.0)

    def pregame(self, home: str, away: str, neutral: bool) -> Pregame:
        s = self.s
        m = lambda t: self.margin.get(t, s.outsider)
        d = lambda t: self.doubt.get(t, 1 / s.ridge)
        edge = 0.0 if neutral else s.home_edge
        gap = m(home) - m(away)
        leagues = self.league.get(home), self.league.get(away)
        far = None not in leagues and leagues[0] != leagues[1]
        between = self.league_average(leagues[0]) - self.league_average(leagues[1]) if far else 0.0
        return Pregame(
            gap + edge,
            s.average_total + self.pace.get(home, 0.0) + self.pace.get(away, 0.0),
            (d(home) + d(away)) ** 0.5, neutral, edge,
            league_gap=between, across=gap if far else 0.0)

    def to_dict(self) -> dict:
        r2 = lambda d: {t: round(v, 3) for t, v in sorted(d.items())}
        return {"settings": asdict(self.s), "margin": r2(self.margin),
                "pace": r2(self.pace), "doubt": r2(self.doubt), "league": self.league}

    @classmethod
    def from_dict(cls, data: dict) -> "Strength":
        out = cls(Settings(**data["settings"]))
        out.margin, out.pace, out.doubt = data["margin"], data["pace"], data["doubt"]
        out.league = data.get("league", {})
        return out


def season_day(day: date) -> int:
    """Days since November 1."""
    return (day - date(day.year - (day.month < 7), 11, 1)).days


def rate(results: list[Result], settings: Settings | None = None, doubt: bool = True,
         leagues: dict[tuple[int, str], str] | None = None) -> tuple[list[Pregame], Strength]:
    """Pregame view of every result, using only earlier days, plus the ratings
    after the last one. `results` must be in date order. leagues: {(season, team):
    conference}; without it, games between leagues aren't treated as special."""
    s = settings or Settings()
    counts = Counter((r.season, t) for r in results for t in (r.home, r.away))
    members = {t for (_, t), n in counts.items() if n >= SEASON_GAMES}
    strength, views = Strength(s), []
    final_margin: dict[str, float] = {}
    final_pace: dict[str, float] = {}
    for season in sorted({r.season for r in results}):
        games = [r for r in results if r.season == season]
        teams = sorted({t for r in games for t in (r.home, r.away)} | members)
        index = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        strength.league = {t: c for (year, t), c in (leagues or {}).items()
                           if year == season and t in members}
        prior = np.array([s.carry * final_margin.get(t, 0.0) if t in members
                          else s.outsider for t in teams])
        prior_pace = np.array([s.carry * final_pace.get(t, 0.0) for t in teams])
        h = np.array([index[r.home] for r in games])
        a = np.array([index[r.away] for r in games])
        target = np.array([np.clip(r.home_score - r.away_score - r.luck, -s.cap, s.cap)
                           - (0 if r.neutral else s.home_edge) for r in games])
        total = np.array([r.home_score + r.away_score - s.average_total
                          for r in games], float)
        day = np.array([r.day.toordinal() for r in games])
        weight = np.array([1.0 if r.home in members and r.away in members
                           else s.outside_weight for r in games])

        def solve(upto: int, today: int) -> None:
            w = weight[:upto] * 0.5 ** ((today - day[:upto]) / s.half_life)
            hh, aa = h[:upto], a[:upto]
            solved = []
            for sign, y, mean in ((-1, target, prior), (1, total, prior_pace)):
                m = np.zeros((n, n))
                np.add.at(m, (hh, hh), w)
                np.add.at(m, (aa, aa), w)
                np.add.at(m, (hh, aa), sign * w)
                np.add.at(m, (aa, hh), sign * w)
                m[np.diag_indices(n)] += s.ridge
                b = s.ridge * mean
                np.add.at(b, hh, w * y[:upto])
                np.add.at(b, aa, sign * w * y[:upto])
                if sign == -1 and doubt:
                    inverse = np.linalg.inv(m)
                    strength.doubt = dict(zip(teams, np.diag(inverse).tolist()))
                    solved.append(inverse @ b)
                else:
                    solved.append(np.linalg.solve(m, b))
            strength.margin = dict(zip(teams, solved[0].tolist()))
            strength.pace = dict(zip(teams, solved[1].tolist()))

        starts = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
        for start, end in zip(starts, np.r_[starts[1:], len(games)]):
            solve(start, day[start])
            for r in games[start:end]:
                view = strength.pregame(r.home, r.away, r.neutral)
                view.day = season_day(r.day)
                views.append(view)
        solve(len(games), day[-1] + 1)
        final_margin, final_pace = dict(strength.margin), dict(strength.pace)
    return views, strength


# Where a team starts before its first season here, in points against an average
# Division I team, by division; 0 is everyone else, mostly NAIA. Chosen on games
# between a Division I team and another from 2023-24 on.
DIVISION_START = {1: 0.0, 2: -22.0, 3: -40.0, 0: -40.0}
LOWER_CAP = 60.0  # these games are often lopsided, so trim margins less


def rate_lower(results: list[Result], division: dict[tuple[int, str], int],
               upper: dict[str, float], settings: Settings | None = None) -> dict[str, float]:
    """Ratings of teams outside Division I after the last result, on the scale of
    `upper`, the Division I ratings. All divisions are solved together, so a team
    is judged by whom its opponents have played, too.

    results: every division's, in date order. division: {(season, team): 1, 2 or 3}."""
    s, before, home = settings or Settings(), {}, Settings.home_edge
    for season in sorted({r.season for r in results}):
        games = [r for r in results if r.season == season]
        teams = sorted({t for r in games for t in (r.home, r.away)})
        index = {t: i for i, t in enumerate(teams)}
        where = np.array([division.get((season, t), 0) for t in teams])
        prior = np.array([DIVISION_START[d] for d in where])
        for t, (gap, d) in before.items():
            if t in index and where[index[t]] == d:
                prior[index[t]] += gap  # against its division's average last season
        h = np.array([index[r.home] for r in games])
        a = np.array([index[r.away] for r in games])
        day = np.array([r.day.toordinal() for r in games])
        w = 0.5 ** ((day[-1] + 1 - day) / s.half_life)
        y = np.array([np.clip(r.home_score - r.away_score, -LOWER_CAP, LOWER_CAP)
                      - (0 if r.neutral else home) for r in games])
        m, b = np.diag(np.full(len(teams), s.ridge)), s.ridge * prior
        for i, j, sign in ((h, h, 1), (a, a, 1), (h, a, -1), (a, h, -1)):
            np.add.at(m, (i, j), sign * w)
        np.add.at(b, h, w * y)
        np.add.at(b, a, -w * y)
        rating = np.linalg.solve(m, b)
        before = {t: (rating[i] - (rating[where == where[i]].mean() if where[i] else
                                   DIVISION_START[0]), where[i]) for t, i in index.items()}
    top = [t for t in teams if where[index[t]] == 1 and t in upper]
    shift = np.mean([upper[t] - rating[index[t]] for t in top]) if top else 0.0
    return {t: float(rating[i] + shift) for t, i in index.items() if where[i] != 1}


def home_cities(places: list[tuple[str, str]]) -> dict[str, str]:
    """The city where each team is most often the listed home team."""
    seen: dict[str, Counter] = {}
    for home, city in places:
        if city:
            seen.setdefault(home, Counter())[city] += 1
    return {t: c.most_common(1)[0][0] for t, c in seen.items()}


def is_neutral(home: str, city: str, cities: dict[str, str]) -> bool:
    return bool(city) and home in cities and cities[home] != city
