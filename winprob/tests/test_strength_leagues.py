"""Games between leagues, and games against teams outside Division I."""
from datetime import date, timedelta

import pytest

from winprob.matchup import BETWEEN, EXTRAS, Matchup
from winprob.strength import Result, Settings, Strength, rate

BIG, SMALL = [f"B{i}" for i in range(6)], [f"S{i}" for i in range(6)]
LEAGUES = {(2026, t): c for c, ts in (("1", BIG), ("2", SMALL)) for t in ts}


def season():
    day, out = date(2026, 11, 10), []
    for _ in range(4):
        for ts in (BIG, SMALL):
            for i in range(6):
                for j in range(i):
                    out.append(Result(2026, day, ts[i], ts[j], 70 + i - j, 70, True))
        for i in range(6):
            out.append(Result(2026, day, BIG[i], SMALL[i], 85, 65, True))
        day += timedelta(days=7)
    return out


def test_only_games_between_leagues_have_a_league_gap():
    _, s = rate(season(), leagues=LEAGUES)
    far, near = s.pregame("B1", "S1", True), s.pregame("B1", "B2", True)
    assert far.league_gap == pytest.approx(
        sum(s.margin[t] for t in BIG) / 6 - sum(s.margin[t] for t in SMALL) / 6)
    assert far.league_gap > 5 and far.across == pytest.approx(far.expected)
    assert near.league_gap == near.across == 0
    assert s.pregame("B1", "Nobody", True).league_gap == 0


def test_the_league_adjustment_is_the_same_from_either_side():
    _, s = rate(season(), leagues=LEAGUES)
    m = Matchup()
    m.weights = [1.0, 3.0] + [0.0] * len(EXTRAS) + [0.3, -0.1]
    assert len(m.weights) == 2 + len(EXTRAS) + len(BETWEEN)
    a, b = s.pregame("B1", "S1", True), s.pregame("S1", "B1", True)
    plain = a.expected
    for v in (a, b):
        m.adjust(v, [0.0] * len(EXTRAS))
    assert a.expected == pytest.approx(-b.expected)
    assert a.expected == pytest.approx(plain + 0.3 * a.league_gap - 0.1 * a.across)


def test_saved_ratings_remember_the_leagues_and_old_files_still_load():
    _, s = rate(season(), leagues=LEAGUES)
    again = Strength.from_dict(s.to_dict())
    assert again.pregame("B1", "S1", True).league_gap == pytest.approx(
        s.pregame("B1", "S1", True).league_gap, abs=0.01)
    old = s.to_dict()
    del old["league"]
    assert Strength.from_dict(old).pregame("B1", "S1", True).league_gap == 0


def test_a_game_against_an_outsider_counts_for_less():
    extra = Result(2026, date(2026, 12, 9), "B1", "Tiny", 71, 70, True)
    base = rate(season())[1].margin["B1"]
    light = rate(season() + [extra])[1].margin["B1"]
    full = rate(season() + [extra], Settings(outside_weight=1.0))[1].margin["B1"]
    assert full < light < base
