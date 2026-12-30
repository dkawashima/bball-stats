"""Who has been playing lately, whether a star has gone missing, and who shoots the
free throws late: inputs the main models don't have.

A star who is hurt, in foul trouble or benched stops showing up in the plays long
before a box score says so. Values come from earlier games only.
"""
import math
import re
from collections import deque

import numpy as np

from . import ncaa
from .features import AT
from .lineups import key
from .playtext import standardize

RAW = ["close_ft_h", "close_ft_a", "usual_ft_h", "usual_ft_a", "active_value",
       "quiet_h", "quiet_a"]
R = {n: i for i, n in enumerate(RAW)}
LATELY = 240  # seconds a player counts as active after his last play
SHOT = re.compile(r"^(.+?) (makes|misses) (.+)$")
OTHERS = [re.compile(p, re.I) for p in (
    r"^(.+?) (?:offensive|defensive) rebound", r"^(.+?) turnover",
    r"committed by (.+?)\.?$|^(.+?) (?:personal|shooting|offensive|flagrant) foul")]
STEAL_OR_BLOCK = (re.compile(r"^(.+?) steals"), re.compile(r"^(.+?) blocks?\b", re.I))
ASSIST = re.compile(r"assisted by (.+?)\.?$|\(([^()]+?) assists\)", re.I)


def names(text: str) -> list[str]:
    """Keys of the players a play shows on the floor."""
    found, lower = [], text.lower()
    if m := SHOT.match(text):
        found.append(m[1])
        if m := ASSIST.search(text):
            found.append(m[1] or m[2])
    else:
        for word, pattern in zip(("rebound", "turnover", "foul"), OTHERS):
            if word in lower:
                m = pattern.search(text)
                break
        else:
            m = STEAL_OR_BLOCK[0].match(text) or STEAL_OR_BLOCK[1].match(text)
        if m:
            found.append(m[1] or m[m.lastindex])
    return [key(n) for n in found]


def shooters(team) -> tuple[float, float]:
    """Free throw percentage of the five who play most, and of the top seven by how
    often they go to the line."""
    if not team or not team.games:
        return math.nan, math.nan
    top = sorted(((team.share(n), team.ft_percentage(n), p.ft_taken)
                  for n, p in team.players.items() if p.games), reverse=True)[:7]
    if not top:
        return math.nan, math.nan
    return (sum(q[1] for q in top[:5]) / len(top[:5]),
            sum(q[1] * (q[2] + 5) for q in top) / sum(q[2] + 5 for q in top))


def follow(plays: list, who) -> dict[int, list[float]]:
    """{play index: RAW} for each play with a readable clock."""
    teams = {1: who.home, -1: who.away}
    close, usual = zip(*(shooters(teams[s]) for s in (1, -1)))
    stars = {}
    for s, t in teams.items():
        best = sorted(((n, p) for n, p in t.players.items() if p.games),
                      key=lambda q: -q[1].production)[:2] if t and t.games else []
        stars[s] = [(n, t.share(n)) for n, _ in best]
    recent, last = {1: deque(maxlen=60), -1: deque(maxlen=60)}, {1: {}, -1: {}}
    out = {}
    for i, (period, clock, _, _, side, text) in enumerate(standardize(plays)):
        left = ncaa.period_seconds_left(period, clock)
        if left is None:
            continue
        played = 2400 - left if period <= 2 else 2400 + (period - 2) * 300 - left
        if side:
            for n in names(text):
                recent[side].append((played, n))
                last[side][n] = played
        value, quiet = {}, {}
        for s, t in teams.items():
            while recent[s] and recent[s][0][0] < played - LATELY:
                recent[s].popleft()
            active = {n for _, n in recent[s] if t and n in t.players}
            value[s] = (sum(t.value(n) for n in active) / len(active)
                        if t and t.games and len(active) >= 2 else math.nan)
            quiet[s] = max(((played - last[s].get(n, 0)) * w for n, w in stars[s]),
                           default=math.nan)
        out[i] = [*close, *usual, value[1] - value[-1], quiet[1], quiet[-1]]
    return out


def signed(x: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """The inputs the trees see; each changes sign with the bench."""
    c = lambda n: raw[:, R[n]]
    margin = x[:, AT["margin"]]
    left = np.maximum(x[:, AT["seconds_left"]], 0) / 2400
    sd = 11 * np.sqrt(left + 0.01)
    ahead = lambda n: np.where(margin > 0, c(n + "_h"), -c(n + "_a"))
    quiet = (c("quiet_a") - c("quiet_h")) / 600
    return np.stack([
        c("close_ft_h") - c("close_ft_a"), c("usual_ft_h") - c("usual_ft_a"),
        ahead("close_ft"), ahead("usual_ft"), c("active_value"),
        c("active_value") * left / sd, quiet, quiet * left], 1).astype(np.float32)
