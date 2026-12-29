from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from winprob import feeds, ncaa
from winprob.strength import DIVISION_START, Result, rate_lower


def test_a_lower_team_is_rated_through_shared_opponents():
    """C never plays Division I, but loses to B, who does."""
    day, results = date(2026, 11, 1), []
    for i in range(30):
        d = day + timedelta(i)
        results += [Result(2026, d, "A", "B", 80, 60, True),
                    Result(2026, d, "B", "C", 80, 70, True)]
    division = {(2026, "A"): 1, (2026, "B"): 2, (2026, "C"): 2}
    r = rate_lower(results, division, {"A": 5.0})
    assert set(r) == {"B", "C"}
    assert r["B"] == pytest.approx(5 - 20, abs=1.5)
    assert r["C"] == pytest.approx(5 - 30, abs=3)


def test_an_unknown_team_starts_at_its_divisions_level():
    r = rate_lower([Result(2026, date(2026, 11, 5), "A", "B", 80, 57, True)],
                   {(2026, "A"): 1, (2026, "B"): 2}, {"A": 0.0})
    assert DIVISION_START[2] - 2 < r["B"] < DIVISION_START[2] + 2


def test_a_new_team_is_named_from_its_opponents_game():
    board = [SimpleNamespace(home="Towson", away="Johns Hopkins"),
             SimpleNamespace(home="Duke", away="Elon")]
    assert feeds.rated_names(["Towson", None], board) == ["Towson", "Johns Hopkins"]
    assert feeds.rated_names([None, "Towson"], board) == ["Johns Hopkins", "Towson"]
    assert feeds.rated_names([None, "Navy"], board) == [None, "Navy"]
    assert feeds.rated_names([None, None], board) == [None, None]
    assert feeds.rated_names(["Duke", "Elon"], board) == ["Duke", "Elon"]


def test_a_listing_without_a_home_team_is_skipped():
    team = {"isHome": False, "nameShort": "A", "score": 1}
    assert ncaa.parse_scoreboard({"data": {"contests": [
        {"contestId": 1, "gameState": "F", "teams": [team, team]}]}}) == []
