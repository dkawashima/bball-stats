"""Team ratings from final scores, refit before every day's games.

A ridge regression explains each result as home rating - away rating + home
court. Ratings are pulled toward last season's, so early-season numbers are
sensible, and recent games can count more. A second regression rates how many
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
    carry: float = 1.0  # share of last season's rating kept
    half_life: float = 200.0  # days until a result counts half
    cap: float = 36.0  # bigger margins are trimmed to this
    home_edge: float = 3.3  # points; zero on neutral courts
    outsider: float = -30.0  # starting rating for non-Division I teams
    average_total: float = 145.0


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

    def swap(self) -> "Pregame":
        """The same matchup when a source lists the teams the other way round,
        which happens on neutral courts: no home court for either."""
        lined = self.rating is not None  # a line has no separate home court part
        return Pregame(-self.expected if lined else self.edge - self.expected, self.total, self.doubt, True,
                       day=self.day,
                       rating=self.edge - self.rating if lined else None,
                       available=-self.available)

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

    def pregame(self, home: str, away: str, neutral: bool) -> Pregame:
        s = self.s
        m = lambda t: self.margin.get(t, s.outsider)
        d = lambda t: self.doubt.get(t, 1 / s.ridge)
        edge = 0.0 if neutral else s.home_edge
        return Pregame(
            m(home) - m(away) + edge,
            s.average_total + self.pace.get(home, 0.0) + self.pace.get(away, 0.0),
            (d(home) + d(away)) ** 0.5, neutral, edge)

    def to_dict(self) -> dict:
        r2 = lambda d: {t: round(v, 3) for t, v in sorted(d.items())}
        return {"settings": asdict(self.s), "margin": r2(self.margin),
                "pace": r2(self.pace), "doubt": r2(self.doubt)}

    @classmethod
    def from_dict(cls, data: dict) -> "Strength":
        out = cls(Settings(**data["settings"]))
        out.margin, out.pace, out.doubt = data["margin"], data["pace"], data["doubt"]
        return out


def season_day(day: date) -> int:
    """Days since November 1."""
    return (day - date(day.year - (day.month < 7), 11, 1)).days


def rate(results: list[Result], settings: Settings | None = None,
         doubt: bool = True) -> tuple[list[Pregame], Strength]:
    """Pregame view of every result, using only earlier days, plus the ratings
    after the last one. `results` must be in date order."""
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

        def solve(upto: int, today: int) -> None:
            w = 0.5 ** ((today - day[:upto]) / s.half_life)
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


def home_cities(places: list[tuple[str, str]]) -> dict[str, str]:
    """The city where each team is most often the listed home team."""
    seen: dict[str, Counter] = {}
    for home, city in places:
        if city:
            seen.setdefault(home, Counter())[city] += 1
    return {t: c.most_common(1)[0][0] for t, c in seen.items()}


def is_neutral(home: str, city: str, cities: dict[str, str]) -> bool:
    return bool(city) and home in cities and cities[home] != city
