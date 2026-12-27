"""Turn a play-by-play into model inputs. Training and live use share this."""
import math
import re
from collections import Counter

import numpy as np

from . import ncaa
from .lineups import AVERAGE_FT, Floor, Lineups, key
from .playtext import standardize
from .possession import Ball
from .strength import Pregame

REGULATION = 40 * 60
MARGIN_SD = 11.0  # assumed SD of a full game's margin around expectation

# name, sign when home and away swap places, monotone direction for home wins
INPUTS = [
    ("margin", -1, 1), ("seconds_left", 1, 0), ("overtime", 1, 0),
    ("expected_margin", -1, 1), ("expected_total", 1, 0), ("doubt", 1, 0),
    ("neutral", 1, 0), ("possession", -1, 1), ("shots_coming", -1, 1),
    ("points_coming", -1, 1), ("shooter_pct", 1, 0), ("shot_clock", 1, 0),
    ("after_basket", -1, 0), ("home_fouls", 1, 0), ("away_fouls", 1, 0),
    ("home_timeouts", 1, 0), ("away_timeouts", 1, 0),
    ("projected_total", 1, 0), ("run", -1, 0), ("versus_expected", -1, 0),
    ("home_regulars", 1, 0), ("away_regulars", 1, 0), ("lineup_edge", -1, 0),
    ("three_luck", -1, 0), ("turnover_edge", -1, 0), ("rebound_edge", -1, 0),
    ("foul_trouble", -1, 0), ("floor_ft", -1, 0), ("tired", -1, 0), ("season_day", 1, 0),
    ("prior_z", -1, 1), ("has_line", 1, 0), ("line_minus_rating", -1, 0),
]
NAMES = [n for n, _, _ in INPUTS]
SIGNS = np.array([s for _, s, _ in INPUTS], float)
MONOTONE = [m for _, _, m in INPUTS]
AT = {n: i for i, n in enumerate(NAMES)}
RUN_SECONDS = 240


def prior_z(margin, seconds_left, expected, total=145.0, possession=0,
            points_coming=0):
    """Random-walk estimate, as a z-score for the home team. Higher-scoring
    games have more possessions, so more room for the margin to move. The
    constants (fit on seasons before 2025) allow for a last shot: without them a
    one-point lead with seconds left looks nearly certain."""
    left = np.maximum(seconds_left, 0.0) / REGULATION
    spread = left + 0.083 * np.sqrt(left) + 0.0041
    sd = MARGIN_SD * np.sqrt(spread * np.clip(total, 100, 200) / 145.0)
    # Free throws count a little less than their points: the other team usually
    # gets the ball next.
    ahead = margin + np.where(points_coming, 0.8 * points_coming, 0.4 * possession)
    return (ahead + expected * left) / sd


def flip(x: np.ndarray) -> np.ndarray:
    """The same states seen with home and away swapped."""
    out = x * SIGNS.astype(x.dtype)
    for a, b in (("home_fouls", "away_fouls"), ("home_timeouts", "away_timeouts"),
                 ("home_regulars", "away_regulars")):
        out[:, [AT[a], AT[b]]] = out[:, [AT[b], AT[a]]]
    return out


THREE = re.compile(r"\b(?:three|3)[- ]point")
FOULER = re.compile(r"committed by (.+?)\.?$|^(.+?) (?:personal|shooting|offensive|flagrant) foul")
AVERAGE_THREE = 0.34


class Tally:
    """Counts from this game, as home minus away. Plays listed twice count once."""

    def __init__(self, home, away):
        self.teams = {1: home, -1: away}
        self.seen = set()
        self.luck = self.turnovers = self.rebounds = 0.0
        self.fouls = {1: Counter(), -1: Counter()}

    def play(self, when: tuple, side: int, text: str, missed: int) -> None:
        """missed: the side whose missed shot is still loose."""
        t = text.lower()
        if not side:
            return
        what = ("three" if THREE.search(t) and ("makes" in t or "misses" in t)
                else "turnover" if "turnover" in t else "rebound" if "rebound" in t
                else "foul" if "foul" in t else None)
        if not what or (when, side, what) in self.seen:
            return
        self.seen.add((when, side, what))
        if what == "three":
            self.luck += side * 3 * (("makes" in t) - AVERAGE_THREE)
        elif what == "turnover":
            self.turnovers -= side
        elif what == "rebound":
            self.rebounds += side * (side == missed)
        elif m := FOULER.search(text):
            self.fouls[side][key(m[1] or m[2])] += 1

    def trouble(self, share_played: float) -> float:
        """Fouls beyond a normal pace, weighted by how much each player usually
        plays. Positive when the away team is in more trouble."""
        def side(s):
            team = self.teams[s]
            if not team or not team.games:
                return 0.0
            return sum(team.share(n) * max(0.0, f - 0.5 - 4.5 * share_played)
                       for n, f in self.fouls[s].items())
        return side(-1) - side(1)


def game_states(plays: list, pre: Pregame,
                who: Lineups | None = None) -> list[tuple[int, list[float]]]:
    """(play index, inputs) for each play with a readable clock and score."""
    who = who or Lineups()
    floor = Floor(who.home_starters, who.away_starters,
                  who.home.players if who.home else (),
                  who.away.players if who.away else ())
    states, history = [], []
    home, away, score_clock = 0, 0, None
    ball, teams = Ball(), {1: who.home, -1: who.away}
    tally = Tally(who.home, who.away)
    half, last_period = None, None
    fouls, timeouts = {1: 0, -1: 0}, {1: 4, -1: 4}
    plays = standardize(plays)
    for i, (period, clock, h, a, side, text) in enumerate(plays):
        left = ncaa.period_seconds_left(period, clock)
        if left is None:
            continue
        if min(period, 2) != half:
            # Team fouls reset at halftime and carry through overtime.
            half, fouls = min(period, 2), {1: 0, -1: 0}
            if half == 2:  # at most three timeouts carry over
                timeouts = {k: min(v, 3) for k, v in timeouts.items()}
        if last_period is not None and period > max(last_period, 2):
            timeouts = {k: v + 1 for k, v in timeouts.items()}
        if period != last_period:
            ball = Ball()
        last_period = period
        gained = {1: 0, -1: 0}
        if h is not None and a is not None and h >= 0 and a >= 0:
            # Plays can be listed out of order, so a score that drops without
            # the clock moving is an old one, not a correction.
            if score_clock == (period, clock):
                h, a = max(h, home), max(a, away)
            gained = {1: h - home, -1: a - away}
            home, away, score_clock = h, a, (period, clock)
        floor.play(text, side, REGULATION - left if period <= 2 else REGULATION)
        t = text.lower()
        if "foul" in t and "turnover" not in t and side:
            fouls[side] += 1
        if ("timeout" in t or "time out" in t) and side and not any(
                w in t for w in ("tv ", "media", "official", "commercial")):
            timeouts[side] = max(0, timeouts[side] - 1)
        now = ncaa.clock_seconds(clock)
        loose = ball.missed if not ball.side and not ball.shots else 0
        tally.play((period, clock), side, text, loose)
        ball.play(now, side, text, gained, fouls.get(side, 0))
        shooter_pct, points_coming = math.nan, 0.0
        if ball.shots:
            team = teams[ball.side]
            shooter_pct = team.ft_percentage(ball.shooter) if team else AVERAGE_FT
            points_coming = ball.side * ball.points_coming(shooter_pct)

        home_regulars, home_value = floor.summary(1, who.home)
        away_regulars, away_value = floor.summary(-1, who.away)
        margin = home - away
        played = (REGULATION - left if period <= 2
                  else REGULATION + (period - 3) * ncaa.OVERTIME
                  + ncaa.OVERTIME - left)
        history.append((played, margin))
        while len(history) > 1 and history[1][0] <= played - RUN_SECONDS:
            history.pop(0)
        share_left = left / REGULATION
        states.append((i, [
            margin, left, float(period > 2), pre.expected, pre.total, pre.doubt,
            float(pre.neutral), ball.side, ball.side * ball.shots,
            points_coming, shooter_pct, ball.clock(now),
            ball.side * ball.after_basket, fouls[1], fouls[-1],
            timeouts[1], timeouts[-1],
            home + away + pre.total * share_left, margin - history[0][1],
            margin - pre.expected * (1 - share_left),
            home_regulars, away_regulars, home_value - away_value,
            tally.luck, tally.turnovers, tally.rebounds,
            tally.trouble(min(1.0, played / REGULATION)),
            floor.ft(1, who.home) - floor.ft(-1, who.away), floor.tired(1, played) - floor.tired(-1, played),
            float(pre.day),
            float(prior_z(margin, left, pre.expected, pre.total, ball.side,
                          points_coming)),
            float(pre.rating is not None),
            0.0 if pre.rating is None else pre.expected - pre.rating,
        ]))
    return states


def decided(period: int, state: list[float]) -> bool:
    """The clock has run out with someone ahead."""
    return period >= 2 and state[1] <= 0 and state[0] != 0
