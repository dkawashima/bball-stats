"""Turn a play-by-play into model inputs. Training and live use share this."""
import math
import re

from . import ncaa
from .ratings import MARGIN_SD

REGULATION = 40 * 60
NAMES = ["margin", "seconds_left", "overtime", "expected_margin",
         "possession", "home_fouls", "away_fouls", "prior_z"]
# Being further ahead, or favored by more, can never lower the home chance.
MONOTONE = [1, 0, 0, 1, 1, 0, 0, 1]

FREE_THROW = re.compile(r"free throw.*?(\d) of (\d)")


def prior_z(margin: float, seconds_left: float, expected: float) -> float:
    """Brownian-motion estimate, as a z-score for the home team."""
    root = math.sqrt(max(seconds_left, 1.0) / REGULATION)
    return (margin / root + expected * root) / MARGIN_SD


def next_possession(text: str, side: int, scored: bool, current: int) -> int:
    """Who has the ball after a play: 1 home, -1 away, 0 unknown.
    side is the team the play belongs to."""
    t = text.lower()
    if "subbing" in t or "timeout" in t or "time out" in t or "assist by" in t:
        return current
    if "free throw" in t:
        shot = FREE_THROW.search(t)
        if not shot:
            return 0  # older feeds don't say whether another is coming
        if shot[1] != shot[2]:
            return side
        return -side if scored else 0
    if scored or "turnover" in t or "foul" in t:
        return -side
    if "rebound" in t or "steal" in t or "gains" in t:
        return side
    if "miss" in t:
        return 0
    return current


def game_states(plays: list, expected: float) -> list[tuple[int, list[float]]]:
    """(play index, inputs) for each play with a readable clock and score."""
    states = []
    home = away = possession = 0
    half, fouls = None, {1: 0, -1: 0}
    for i, (period, clock, h, a, by_home, text) in enumerate(plays):
        left = ncaa.period_seconds_left(period, clock)
        if left is None:
            continue
        # Team fouls reset at halftime and carry through overtime.
        if min(period, 2) != half:
            half, fouls = min(period, 2), {1: 0, -1: 0}
        scored = False
        if h is not None and a is not None and h >= 0 and a >= 0:
            scored = h + a > home + away
            home, away = h, a
        side = 1 if by_home else -1
        t = text.lower()
        if "foul" in t and "turnover" not in t:
            fouls[side] += 1
        possession = next_possession(text, side, scored, possession)
        margin = home - away
        states.append((i, [margin, left, float(period > 2), expected, possession,
                           fouls[1], fouls[-1], prior_z(margin, left, expected)]))
    return states


def decided(period: int, state: list[float]) -> bool:
    """The clock has run out with someone ahead."""
    return period >= 2 and state[1] <= 0 and state[0] != 0
