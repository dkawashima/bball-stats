"""The second win model: three tree models, a network that reads every play in
order, in the last five minutes a table of how possessions finish games, and a
small adjustment for who has been playing (habits.py).

It knows more than the first model: how the possession began (basket, steal,
dead ball, rebound), the seconds left on the shot clock, what the last possession
scored, the possession arrow, and the box score so far. Signed inputs are home
minus away, or +1 home and -1 away. Everything is predicted from both benches and
averaged, so the two sides always add up to 1.
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import erf

from . import habits, ncaa
from .features import AT, FOULER, SIGNS, THREE, game_states
from .lineups import Floor, key
from .playtext import standardize
from .possession import FOUL, Ball, TeamFouls

BASE = 31  # inputs shared with the first model
MORE = [
    "pos", "loose", "shots", "one_one", "start", "prev_pts", "elapsed", "limit",
    "chance", "ato", "arrow", "arrow_known", "pre_tip", "poss_no", "stoppage", "last5",
    "h_fga2", "a_fga2", "h_fgm2", "a_fgm2", "h_fga3", "a_fga3", "h_fgm3", "a_fgm3",
    "h_rim", "a_rim", "h_rimm", "a_rimm", "h_fta", "a_fta", "h_ftm", "a_ftm",
    "h_orb", "a_orb", "h_drb", "a_drb", "h_tov", "a_tov", "h_poss", "a_poss",
    "h_four", "a_four", "h_out", "a_out", "h_star", "a_star", "lead_max_h",
    "lead_max_a", "lead_avg", "lead_changes", "m_half", "since_score_h",
    "since_score_a", "orb_run"]
Z = {n: i for i, n in enumerate(MORE)}
# How the possession began.
UNKNOWN, BASKET, FREE_THROW, DEF_REBOUND, STEAL, DEAD_BALL, OFF_REBOUND, TIP, SIDE_OUT = range(9)
KINDS = ["made2", "made3", "madeR", "miss2", "miss3", "missR", "ftm", "ftx", "dreb",
         "oreb", "tov", "stl", "foul", "sfoul", "tmo", "media", "sub", "jump", "blk",
         "ofoul"]
K = {n: i for i, n in enumerate(KINDS)}
MADE, FOULS, PAUSE = ("made2", "made3", "madeR"), ("foul", "sfoul", "ofoul"), ("tmo", "media")
ONCE = ("tov", "stl", "dreb", "oreb", *FOULS, "jump")  # feeds sometimes list these twice
RIM = re.compile(r"layup|dunk|tip shot|tip-in|tipin|putback|lay-up")
STEALS = re.compile(r"steals\)|steals the ball|\bsteals?\b")
# Who is on the floor is only known in the newest seasons, so it was not learned.
FLOOR = [AT[n] for n in ("home_regulars", "away_regulars", "lineup_edge", "floor_ft", "tired")]


def kind_of(text: str, offensive: bool) -> str | None:
    """text: lower case. offensive: would a rebound be an offensive one?"""
    if "free throw" in text:
        return "ftm" if "makes" in text else "ftx" if "miss" in text else None
    if "assist by" in text:
        return None
    if "makes" in text or text.endswith("dunks.") or " dunks" in text:
        rim = RIM.search(text) or "dunks" in text
        return "made3" if THREE.search(text) else "madeR" if rim else "made2"
    if "misses" in text or "missed" in text:
        return "miss3" if THREE.search(text) else "missR" if RIM.search(text) else "miss2"
    if "turnover" in text:
        return "tov"
    if "rebound" in text:
        return "oreb" if offensive else "dreb"
    if "offensive foul" in text:
        return "ofoul"
    if FOUL.search(text):
        return "sfoul" if "shooting" in text else "foul"
    if "timeout" in text or "time out" in text:
        return "media" if any(w in text for w in ("tv ", "media", "official",
                                                  "commercial")) else "tmo"
    if "block" in text:
        return "blk"
    if "gains poss" in text or "won by" in text:
        return "jump"
    if STEALS.search(text):
        return "stl"
    return "sub" if text[:3] == "sub" or " in for " in text else None


class SeasonBall(Ball):
    """The shot clock went back to 30 after an offensive rebound before 2019-20,
    and was 35 seconds before 2015-16."""

    def __init__(self, season: int):
        super().__init__()
        self.season = season

    def give(self, side, left, limit=30.0, after_basket=False):
        if self.season < 2019 and limit == 20.0:
            limit = 30.0
        if self.season < 2015 and limit == 30.0:
            limit = 35.0
        super().give(side, left, limit, after_basket)


def states(plays: list, pre, who, season: int = 2026) -> tuple | None:
    """What was known after each play: the first model's inputs, MORE, the plays
    so far at this clock time (kinds x sides), the period, its clock, the line, and
    who has been playing (habits.RAW)."""
    basic = dict(game_states(plays, pre, who))
    teams = {1: who.home, -1: who.away}
    floor = Floor(who.home_starters, who.away_starters,
                  who.home.players if who.home else (), who.away.players if who.away else ())
    stars = {s: [n for n, _ in sorted(((n, p.production) for n, p in t.players.items()
                                       if p.games), key=lambda q: -q[1])[:2]]
             if t and t.games else [] for s, t in teams.items()}
    count, personal = {1: Counter(), -1: Counter()}, {1: Counter(), -1: Counter()}
    seen, bags, rows = set(), {}, []
    ball = SeasonBall(season)
    home = away = 0
    score_clock = half = last_period = undo = None
    fouls = TeamFouls()
    start, scored_last, chance, after_timeout, stopped = UNKNOWN, 0.0, 1, 0, 0.0
    arrow, tipped, before_tip = 0, False, 1.0
    owner = began = number = 0  # who has had the ball, the margin then, possessions so far
    history = []
    high = low = margin_was = leader = changes = 0
    at_half = area = last_time = 0.0
    last_score = {1: 0.0, -1: 0.0}
    for i, (period, clock, h, a, side, text) in enumerate(standardize(plays)):
        left = ncaa.period_seconds_left(period, clock)
        if left is None:
            continue
        t, now = text.lower(), ncaa.clock_seconds(clock)
        if min(period, 2) != half:
            half, fouls = min(period, 2), TeamFouls()
        if period != last_period:
            if period == 2:
                at_half = home - away
            ball, owner, began = SeasonBall(season), 0, home - away
            start, chance, after_timeout, scored_last, stopped = TIP, 1, 0, 0.0, 1.0
            before_tip = float(period != 2)
            if period == 2 and arrow:  # the arrow starts the second half
                ball.side = owner = arrow
                ball.since, ball.limit = now if now < 1190 else 1200.0, 30.0
                arrow = -arrow
            last_period = period
        gained = {1: 0, -1: 0}
        if h is not None and a is not None and h >= 0 and a >= 0:
            if score_clock == (period, clock):
                h, a = max(h, home), max(a, away)
            gained = {1: h - home, -1: a - away}
            home, away, score_clock = h, a, (period, clock)
        played = 2400 - left if period <= 2 else 2400 + (period - 3) * 300 + 300 - left
        margin = home - away
        fouls.play(side, t)
        floor.play(text, side, min(played, 2400))
        loose = ball.missed if not ball.side and not ball.shots else 0
        kind = kind_of(t, side == loose and side != 0)
        if kind == "sfoul" and fouls.count.get(side, 0) >= 7:
            kind = "foul"  # the training plays don't tell them apart in the bonus
        bag = bags.setdefault((period, now), np.zeros(2 * len(KINDS), np.int8))
        twice = (period, clock, side, kind) in seen
        ball.play(now, side, text, gained, fouls.count.get(side, 0))
        if kind in PAUSE:
            after_timeout, stopped = 1, 1.0
        elif kind in FOULS or kind == "jump":
            stopped = 1.0
        elif kind in (*MADE, "miss2", "miss3", "missR", "dreb", "oreb", "stl"):
            stopped, after_timeout = 0.0, 0
        if period != 2 and side and kind and kind != "sub" and kind not in PAUSE:
            before_tip = 0.0
        if kind and side and not (twice and kind in ONCE):
            slot = K[kind] * 2 + (side < 0)
            bag[slot] = min(bag[slot] + 1, 5)
            if kind in FOULS:
                q = FOULER.search(text)
                if q and (period, clock, side, "pf") not in seen:
                    personal[side][key(q[1] or q[2])] += 1
                    seen.add((period, clock, side, "pf"))
            count[side][kind] += 1
        elif kind in PAUSE:
            bag[K[kind] * 2 + (side < 0)] = 1
        if kind:
            seen.add((period, clock, side, kind))
        if kind == "jump" and side and (period, clock, "jump") not in seen:
            seen.add((period, clock, "jump"))
            if not tipped and period == 1 and played < 60:
                arrow, tipped = -side, True
            elif period > 2 and now >= 295:
                arrow = -side
            elif played >= 60 and arrow:
                arrow = -arrow
        if ball.side and ball.side != owner:
            if (undo and undo[0] == period and -2 <= undo[1] - now <= 8
                    and undo[2] == ball.side
                    and kind in ("foul", "sfoul")):  # basket and one: the same trip goes on
                _, _, owner, began, start, chance, scored_last = undo
                history.pop()
                number -= 1
                count[owner]["poss"] -= 1
                undo = None
            else:
                if not tipped and not arrow and period == 1 and now > 1100:
                    ended = (*MADE, "dreb", "stl", "tov", "ofoul")  # by the other side
                    arrow, tipped = ball.side if kind in ended else -ball.side, True
                if owner:
                    undo = (period, now, owner, began, start, chance, scored_last)
                    scored_last = float(margin - began)
                    history.append(margin - began)
                    number += 1
                    count[owner]["poss"] += 1
                live = kind == "tov" and STEALS.search(t)
                start = {**dict.fromkeys(MADE, BASKET), "ftm": FREE_THROW,
                         "dreb": DEF_REBOUND, "stl": STEAL, "ofoul": DEAD_BALL,
                         "tov": STEAL if live else DEAD_BALL, "jump": TIP,
                         "oreb": OFF_REBOUND, "foul": SIDE_OUT, "sfoul": SIDE_OUT,
                         }.get(kind, UNKNOWN)
                began, owner, chance = margin, ball.side, 1
        elif ball.side and kind == "oreb" and not twice:
            chance, start = chance + 1, OFF_REBOUND
        elif kind == "stl" and ball.side == owner and start == DEAD_BALL:
            start = STEAL  # ESPN lists the steal after the turnover
        elif (ball.side and kind in ("foul", "sfoul") and side == -ball.side
              and ball.since == now):
            start = SIDE_OUT
        area += (played - last_time) * margin_was
        last_time = played
        if margin != margin_was:
            for s in (1, -1):
                if gained[s]:
                    last_score[s] = played
        margin_was, sign = margin, (margin > 0) - (margin < 0)
        if sign:
            changes += bool(leader and sign != leader)
            leader = sign
        high, low = max(high, margin), min(low, margin)
        if i not in basic:
            continue

        def share(s, risky):
            team = teams[s]
            return sum((team.share(n) if team and team.games else 0.5)
                       for n, f in personal[s].items() if risky(f))

        def on_floor(s):
            known = stars[s] and 4 <= len(floor.on[s]) <= 6
            return sum(n in floor.on[s] for n in stars[s]) if known else math.nan

        def trouble(f):
            return f == 4 or (f >= 2 and period == 1) or (f == 3 and played < 1800)
        box = []
        c, d = count[1], count[-1]
        for names in (("made2", "madeR", "miss2", "missR"), ("made2", "madeR"),
                      ("made3", "miss3"), ("made3",), ("madeR", "missR"), ("madeR",),
                      ("ftm", "ftx"), ("ftm",), ("oreb",), ("dreb",), ("tov", "ofoul"),
                      ("poss",)):
            box += [sum(c[n] for n in names), sum(d[n] for n in names)]
        more = [
            ball.side, loose if not ball.side else 0, ball.side * ball.shots,
            ball.one_and_one, start, scored_last,
            ball.since - now if ball.side and not ball.shots else math.nan,
            ball.limit, chance, after_timeout, arrow, float(tipped), before_tip, number,
            stopped, sum(history[-5:]), *box,
            share(1, trouble), share(-1, trouble),
            share(1, lambda f: f >= 5), share(-1, lambda f: f >= 5),
            on_floor(1), on_floor(-1), high, -low, area / max(played, 1), changes, at_half,
            played - last_score[1], played - last_score[-1], chance - 1]
        rows.append((basic[i], more, bag.copy(), period, now, i))
    if not rows:
        return None
    x = np.array([r[0] for r in rows], np.float32)
    x[:, FLOOR] = np.nan
    z = np.array([r[1] for r in rows], np.float32)
    z[:, [Z["h_star"], Z["a_star"]]] = np.nan
    recent = habits.follow(plays, who)
    return (x[:, :BASE], z, np.array([r[2] for r in rows], np.float32),
            np.array([r[3] for r in rows]), np.array([r[4] for r in rows], np.float32),
            x[:, [AT["has_line"], AT["line_minus_rating"]]],
            np.array([recent[r[5]] for r in rows], np.float32))


# the same moment from the other bench

NEGATE = [Z[n] for n in ("pos", "loose", "shots", "prev_pts", "arrow", "last5", "lead_avg",
                         "m_half")]
SWAP = [(Z[n], Z["a" + n[1:]]) for n in MORE if n.startswith("h_")] + [
    (Z["lead_max_h"], Z["lead_max_a"]), (Z["since_score_h"], Z["since_score_a"])]


def flip_x(x):
    y = x * np.array(SIGNS[:BASE], np.float32)
    for n in ("fouls", "timeouts", "regulars"):
        a, b = AT["home_" + n], AT["away_" + n]
        y[:, [a, b]] = y[:, [b, a]]
    return y


def flip_z(z):
    y = z.copy()
    y[:, NEGATE] *= -1
    for a, b in SWAP:
        y[:, a], y[:, b] = z[:, b], z[:, a]
    return y


OTHER_LINE = np.array([1, -1], np.float32)


# the network

SEEN = [AT[n] for n in (
    "margin", "seconds_left", "overtime", "expected_margin", "expected_total", "neutral",
    "possession", "shots_coming", "points_coming", "shot_clock", "after_basket",
    "home_fouls", "away_fouls", "home_timeouts", "away_timeouts", "projected_total", "run",
    "versus_expected", "three_luck", "foul_trouble", "season_day", "prior_z")]
SCALE = np.array([15, 1200, 1, 10, 145, 1, 1, 2, 2, 30, 1, 8, 8, 3, 3, 145, 8, 12, 8, 2, 100,
                  1.5], np.float32)
CENTER = np.array([0, 1200, 0, 0, 145, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 145, 0, 0, 0, 0, 60, 0],
                  np.float32)
MORE_SCALE = np.array([1, 1, 2, 1, 5, 3, 20, 30, 1, 1, 1, 1, 1, 60, 1, 5] + [25] * 24
                      + [1] * 6 + [12, 12, 10, 5, 10, 100, 100, 1], np.float32)


def pack(x, z, line):
    floor = np.zeros((len(x), 4), np.float32)  # places kept for who is on the floor
    y = np.c_[(x[:, SEEN] - CENTER) / SCALE, z / MORE_SCALE, floor, line / [1, 5]]
    return np.nan_to_num(np.clip(y, -6, 6)).astype(np.float32)


def gelu(x):
    return x * 0.5 * (1 + erf(x / math.sqrt(2)))


class Network:
    """Reads one row per clock time (a gated recurrent unit), then answers for the
    newest play from both benches. Plain numpy, so the server needs no PyTorch."""

    def __init__(self, w: dict):
        self.w = w

    def step(self, x, h):
        w = self.w
        a = x @ w["rnn.weight_ih_l0"].T + w["rnn.bias_ih_l0"]
        b = h @ w["rnn.weight_hh_l0"].T + w["rnn.bias_hh_l0"]
        (r1, u1, n1), (r2, u2, n2) = np.split(a, 3, -1), np.split(b, 3, -1)
        reset, update = 1 / (1 + np.exp(-r1 - r2)), 1 / (1 + np.exp(-u1 - u2))
        return (1 - update) * np.tanh(n1 + reset * n2) + update * h

    def __call__(self, rows, newest, past):
        """rows: (2 benches, plays, inputs). past: the rows it reads before the newest."""
        w = self.w
        x = gelu(rows @ w["inp.0.weight"].T + w["inp.0.bias"])
        h = np.zeros((2, x.shape[-1]), np.float32)
        for i in [*past, -1]:
            h = self.step(x[:, i], h)
        y = gelu(np.c_[h, newest] @ w["head.0.weight"].T + w["head.0.bias"])
        a, b = (y @ w["head.3.weight"].T + w["head.3.bias"])[:, 0]
        return (a - b) / 2


# the last five minutes

class Endgame:
    """Win chance worked back from the buzzer through past possessions. Two tables, from
    the offense's side: at the start of a possession, and part way through one."""
    MOST, MAX_LEAD, USED = 300, 25, (6.0, 14.0)

    def __init__(self, fresh, midway):
        self.fresh, self.midway = fresh, midway

    @staticmethod
    def fouls(n):
        return 0 if n < 7 else 1 if n < 10 else 2

    def look(self, table, edge, left, lead, a, b):
        t = min(max(left, 0.0), self.MOST)
        lo = max(int(t), 1 if left > 0 else 0)
        hi = max(min(int(t) + 1, self.MOST), lo)
        part = t - int(t)
        m = min(max(round(lead), -self.MAX_LEAD), self.MAX_LEAD) + self.MAX_LEAD
        e = (min(max(edge, -24.0), 24.0) + 24) / 8
        i = min(int(e), 5)
        at = lambda q: float(table[i, q, m, a, b] * (1 - e + i) + table[i + 1, q, m, a, b]
                             * (e - i))
        return at(lo) * (1 - part) + at(hi) * part

    def __call__(self, x, z) -> float | None:
        g = lambda n: float(x[AT[n]])
        left, shots = g("seconds_left"), z[Z["shots"]]
        if left > self.MOST:
            return None
        side = int(np.sign(z[Z["pos"]] if not shots else shots))
        lead, edge = g("margin"), g("expected_margin")
        ours, theirs = self.fouls(g("home_fouls")), self.fouls(g("away_fouls"))
        if not side:
            return (self.look(self.fresh, edge, left, lead, theirs, ours)
                    + 1 - self.look(self.fresh, -edge, left, -lead, ours, theirs)) / 2
        lead, edge = side * lead, side * edge
        if side < 0:
            ours, theirs = theirs, ours
        if not shots:
            used = z[Z["elapsed"]]
            used = int(np.digitize(0.0 if math.isnan(used) else used, self.USED))
            v = self.look(self.midway, edge, left, lead, used, ours)
        else:
            p = g("shooter_pct")
            p = p if math.isfinite(p) else 0.715
            after = lambda q: 1 - self.look(self.fresh, -edge, left, -q, ours, theirs)
            keep = lambda q: self.look(self.fresh, edge, left, q, theirs, ours)
            miss = lambda q: 0.88 * after(q) + 0.12 * keep(q)
            one = lambda q: p * after(q + 1) + (1 - p) * miss(q)
            two = lambda q: p * one(q + 1) + (1 - p) * one(q)
            n = round(abs(float(shots)))
            if n <= 1:
                v = one(lead)
            elif z[Z["one_one"]] > 0:
                v = p * one(lead + 1) + (1 - p) * miss(lead)
            else:
                v = two(lead) if n == 2 else p * two(lead + 1) + (1 - p) * two(lead)
        return v if side > 0 else 1 - v


# the trees

def possession_inputs(x, z, period, clock):
    """For the model of the points still to come in this possession."""
    s = np.sign(z[:, Z["pos"]])
    more, base = lambda n: z[:, Z[n]], lambda n: x[:, AT[n]]
    ours = lambda a, b: np.where(s > 0, a, b)
    side = lambda n: ours(more("h_" + n), more("a_" + n))
    other = lambda n: ours(more("a_" + n), more("h_" + n))
    shot_clock = np.minimum(np.maximum(0, more("limit") - more("elapsed")), clock)
    return np.stack([
        more("start"), shot_clock, more("elapsed"), more("chance"), more("ato"),
        more("stoppage"), clock, s * base("expected_margin"), base("expected_total"),
        s * base("margin"), abs(more("shots")), more("one_one"), abs(base("points_coming")),
        ours(base("away_fouls"), base("home_fouls")),
        ours(base("home_fouls"), base("away_fouls")),
        s * more("prev_pts"), s * more("last5"), period > 1,
        base("neutral"), s > 0, base("season_day"),
        ours(base("home_regulars"), base("away_regulars")),
        (side("fgm2") + 1.5 * side("fgm3") + 15) / (side("fga2") + side("fga3") + 30),
        (side("orb") + 3) / (side("orb") + other("drb") + 10),
        (side("tov") + 3) / (side("poss") + 18), (other("tov") + 3) / (other("poss") + 18),
        base("seconds_left")], 1).astype(np.float32)


class Trees:
    """Three views, averaged. A: the first model's inputs. B, C: a model of the final
    margin first, then trees on what it says (C also sees everything else)."""

    def __init__(self, points, margins, views, columns):
        self.points, self.margins, self.views, self.columns = points, margins, views, columns

    @staticmethod
    def both(booster, a, b):
        q = booster.predict(np.concatenate([a, b]), raw_score=True, num_threads=1)
        return (q[:len(a)] - q[len(a):]) / 2

    def __call__(self, x, z, line, period, clock):
        q = np.zeros(len(x), np.float32)
        held = z[:, Z["pos"]] != 0
        if held.any():
            f = possession_inputs(x, z, period, clock)
            q[held] = self.points.predict(f[held], num_threads=1)
            q *= np.sign(z[:, Z["pos"]])
        a = np.c_[x, line, z, q].astype(np.float32)
        b = np.c_[flip_x(x), line * OTHER_LINE, flip_z(z), -q].astype(np.float32)
        margin = np.mean([self.both(m, a[:, self.columns], b[:, self.columns])
                          for m in self.margins], 0)
        left = np.maximum(x[:, AT["seconds_left"]], 0) / 2400
        total = np.clip(x[:, AT["expected_total"]], 100, 200) / 145
        expected = x[:, 0] + x[:, AT["expected_margin"]] * left
        zed = (expected + margin) / (11 * np.sqrt(
            (left + 0.083 * np.sqrt(left) + 0.0041) * total))
        a = np.c_[a, margin, zed].astype(np.float32)
        b = np.c_[b, -margin, -zed].astype(np.float32)
        out = 0
        for name, (slope, boosters, columns) in self.views.items():
            base = a[:, AT["prior_z"]] if name == "A" else zed
            out = out + slope * base + np.mean(
                [self.both(m, a[:, columns], b[:, columns]) for m in boosters], 0)
        return out / len(self.views)


class Habits:
    """Two sets of trees that differ only in whether they see habits.signed(). Half of
    the difference between them is added to the answer."""

    def __init__(self, without: list, seeing: list):
        self.without, self.seeing = without, seeing

    def __call__(self, x, z, line, raw) -> float:
        a = np.c_[x, line, z].astype(np.float32)
        b = np.c_[flip_x(x), line * OTHER_LINE, flip_z(z)].astype(np.float32)
        new = habits.signed(x, raw)
        most = np.mean([Trees.both(m, np.c_[a, new], np.c_[b, -new]) for m in self.seeing])
        return float(most - np.mean([Trees.both(m, a, b) for m in self.without])) / 2


class DeepModel:
    def __init__(self, trees: Trees, networks: list[Network], endgame: Endgame,
                 habits: Habits | None = None):
        self.trees, self.networks, self.endgame = trees, networks, endgame
        self.habits = habits

    def log_odds(self, known: tuple) -> float:
        """Home team's, after the newest play. known: from states()."""
        x, z, bags, period, clock, line, raw = known
        change = self.habits(x[-1:], z[-1:], line[-1:], raw[-1:]) if self.habits else 0.0
        x0, zf = flip_x(x), flip_z(z)
        other = line * OTHER_LINE
        shooting = z[:, Z["shots"]] != 0
        bags = bags.copy()
        waiting = np.zeros(bags.shape[1], bool)
        waiting[2 * K["foul"]:2 * K["sfoul"] + 2] = True
        bags[shooting] *= waiting  # as trained: a state before free throws holds no results
        ours, theirs = pack(x, z, line), pack(x0, zf, other)
        rows = np.stack([np.c_[ours, bags],
                         np.c_[theirs, bags.reshape(-1, len(KINDS), 2)[:, :, ::-1]
                               .reshape(len(x), -1)]]).astype(np.float32)
        # It reads the last row at each clock time, and each state before a free throw.
        past = [i for i in range(len(x) - 1)
                if (period[i], clock[i]) != (period[i + 1], clock[i + 1])
                or (shooting[i] and z[i, Z["shots"]] != z[i + 1, Z["shots"]])]
        newest = np.stack([ours[-1], theirs[-1]])
        read = float(np.mean([float(n.w["sl"]) * x[-1, AT["prior_z"]] + n(rows, newest, past)
                              for n in self.networks]))
        tree = float(self.trees(x[-1:], z[-1:], line[-1:], period[-1:], clock[-1:])[0])
        answer = (tree + read) / 2
        table = self.endgame(x[-1], z[-1])
        if table is None:
            return answer + change
        table = min(max(table, 0.002), 0.998)
        left = max(float(x[-1, AT["seconds_left"]]), 0.0)
        weight = 0.5 if period[-1] > 2 else 0.3 + 0.3 * math.exp(-left / 15)
        return answer * (1 - weight) + weight * math.log(table / (1 - table)) + change

    def predict(self, plays: list, pre, who, season: int = 2026) -> float | None:
        """Home win probability after the last of these plays."""
        known = states(plays, pre, who, season)
        return None if known is None else 1 / (1 + math.exp(-self.log_odds(known)))

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        trees, names = self.trees, {}
        parts = [("points", trees.points)] + [
            (f"margin{i}", m) for i, m in enumerate(trees.margins)]
        for name, (slope, boosters, columns) in trees.views.items():
            names[name] = {"slope": slope, "columns": columns, "models": len(boosters)}
            parts += [(f"{name}{i}", m) for i, m in enumerate(boosters)]
        if self.habits:
            parts += [(f"habits_{n}{i}", m) for n in ("without", "seeing")
                      for i, m in enumerate(getattr(self.habits, n))]
        for name, booster in parts:
            booster.save_model(str(folder / f"{name}.txt"))
        (folder / "deep.json").write_text(json.dumps(
            {"margins": len(trees.margins), "columns": trees.columns, "views": names,
             "networks": len(self.networks),
             "habits": len(self.habits.seeing) if self.habits else 0}))
        for i, n in enumerate(self.networks):
            np.savez_compressed(folder / f"network{i}.npz", **n.w)
        np.savez_compressed(folder / "endgame.npz", fresh=self.endgame.fresh.round(4),
                            midway=self.endgame.midway.round(4))

    @classmethod
    def load(cls, folder: Path) -> "DeepModel | None":
        folder = Path(folder)
        if not (folder / "deep.json").exists():
            return None
        info = json.loads((folder / "deep.json").read_text())
        read = lambda n: lgb.Booster(model_file=str(folder / f"{n}.txt"))
        views = {n: (v["slope"], [read(f"{n}{i}") for i in range(v["models"])], v["columns"])
                 for n, v in info["views"].items()}
        trees = Trees(read("points"), [read(f"margin{i}") for i in range(info["margins"])],
                      views, info["columns"])
        networks = [Network(dict(np.load(folder / f"network{i}.npz")))
                    for i in range(info["networks"])]
        end = np.load(folder / "endgame.npz")
        n = info.get("habits", 0)
        extra = Habits(*([read(f"habits_{k}{i}") for i in range(n)]
                         for k in ("without", "seeing"))) if n else None
        return cls(trees, networks, Endgame(end["fresh"], end["midway"]), extra)
