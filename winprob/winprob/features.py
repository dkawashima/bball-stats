"""Turn a play-by-play into model inputs. Training and live use share this."""
import math
import re

import numpy as np

from . import ncaa
from .lineups import Floor, Lineups
from .strength import Pregame

REGULATION = 40 * 60
MARGIN_SD = 11.0  # assumed SD of a full game's margin around expectation

# name, sign when home and away swap places, monotone direction for home wins
INPUTS = [
    ("margin", -1, 1), ("seconds_left", 1, 0), ("overtime", 1, 0),
    ("expected_margin", -1, 1), ("expected_total", 1, 0), ("doubt", 1, 0),
    ("neutral", 1, 0), ("possession", -1, 1), ("shots_coming", -1, 1),
    ("home_fouls", 1, 0), ("away_fouls", 1, 0),
    ("home_timeouts", 1, 0), ("away_timeouts", 1, 0),
    ("projected_total", 1, 0), ("run", -1, 0), ("versus_expected", -1, 0),
    ("home_regulars", 1, 0), ("away_regulars", 1, 0), ("lineup_edge", -1, 0),
    ("prior_z", -1, 1),
]
NAMES = [n for n, _, _ in INPUTS]
SIGNS = np.array([s for _, s, _ in INPUTS], float)
MONOTONE = [m for _, _, m in INPUTS]
AT = {n: i for i, n in enumerate(NAMES)}
RUN_SECONDS = 240

COUNTED = re.compile(r"(\d)(?:st|nd|rd)? of (\d)")


def prior_z(margin, seconds_left, expected, total=145.0, possession=0):
    """Random-walk estimate, as a z-score for the home team. Higher-scoring
    games have more possessions, so more room for the margin to move. The
    constants (fit on seasons before 2025) allow for a last shot: without them a
    one-point lead with seconds left looks nearly certain."""
    left = np.maximum(seconds_left, 0.0) / REGULATION
    spread = left + 0.083 * np.sqrt(left) + 0.0041
    sd = MARGIN_SD * np.sqrt(spread * np.clip(total, 100, 200) / 145.0)
    return (margin + 0.3 * possession + expected * left) / sd


def flip(x: np.ndarray) -> np.ndarray:
    """The same states seen with home and away swapped."""
    out = x * SIGNS.astype(x.dtype)
    for a, b in (("home_fouls", "away_fouls"), ("home_timeouts", "away_timeouts"),
                 ("home_regulars", "away_regulars")):
        out[:, [AT[a], AT[b]]] = out[:, [AT[b], AT[a]]]
    return out


def after_play(text: str, side: int, scored: bool, ball: int) -> tuple[int, int]:
    """(who has the ball, free throws still to come), signed 1 home, -1 away.
    side is the team the play belongs to; ball is who had it before."""
    t = text.lower()
    if ("subbing" in t or "substitution" in t or "timeout" in t
            or "time out" in t or "assist by" in t):
        return ball, 0
    if "free throw" in t:
        if "technical" in t:
            return ball, 0
        shot = COUNTED.search(t)
        if not shot:
            return 0, 0  # older feeds don't say whether another is coming
        one_and_one = "1-and-1" in t or "one-and-one" in t or "1 and 1" in t
        taken, given = int(shot[1]), 2 if one_and_one else int(shot[2])
        if taken < given and (scored or not one_and_one):
            return side, side * (given - taken)
        return (-side if scored else 0), 0
    if scored or "turnover" in t or "foul" in t:
        return -side, 0
    if "steals the ball from" in t:
        return -side, 0  # listed under the team that lost it
    if "rebound" in t or "steal" in t or "gains" in t:
        return side, 0
    if "miss" in t:
        return 0, 0
    return ball, 0


def game_states(plays: list, pre: Pregame,
                who: Lineups | None = None) -> list[tuple[int, list[float]]]:
    """(play index, inputs) for each play with a readable clock and score."""
    who = who or Lineups()
    floor = Floor(who.home_starters, who.away_starters,
                  who.home.players if who.home else (),
                  who.away.players if who.away else ())
    states, history = [], []
    home = away = ball = coming = 0
    half, last_period = None, None
    fouls, timeouts = {1: 0, -1: 0}, {1: 4, -1: 4}
    for i, (period, clock, h, a, by_home, text) in enumerate(plays):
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
        last_period = period
        scored = False
        if h is not None and a is not None and h >= 0 and a >= 0:
            scored = h + a > home + away
            home, away = h, a
        side = {True: 1, False: -1}.get(by_home, 0)
        floor.play(text, side)
        t = text.lower()
        if "foul" in t and "turnover" not in t and side:
            fouls[side] += 1
        if ("timeout" in t or "time out" in t) and side and not any(
                w in t for w in ("tv ", "media", "official", "commercial")):
            timeouts[side] = max(0, timeouts[side] - 1)
        ball, coming = after_play(text, side, scored, ball)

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
            float(pre.neutral), ball, coming, fouls[1], fouls[-1],
            timeouts[1], timeouts[-1],
            home + away + pre.total * share_left, margin - history[0][1],
            margin - pre.expected * (1 - share_left),
            home_regulars, away_regulars, home_value - away_value,
            float(prior_z(margin, left, pre.expected, pre.total, ball)),
        ]))
    return states


def decided(period: int, state: list[float]) -> bool:
    """The clock has run out with someone ahead."""
    return period >= 2 and state[1] <= 0 and state[0] != 0
