from datetime import date

from winprob.matchup import Facts, Matchup
from winprob.refresh import fill_boxes, player_usage
from winprob.strength import Result

ROW = ["Al Smith", True, 30.0] + [2.0] * 12
FIVE = [[f"{n} Smith"] + ROW[1:] for n in ("Al", "Bo", "Cy", "Di", "Ed")]
BOX = {"home": FIVE, "away": FIVE}


def test_ncaa_box_is_used_only_where_espn_has_none():
    known = [["Al Smith", True, 25.0, 9.0, 1, 2]]
    facts = [Facts(home=known, away=known), Facts(), Facts(), Facts()]
    half = {"home": FIVE, "away": []}
    assert fill_boxes(facts, ["1", "2", "3", "4"], {"1": BOX, "2": BOX, "4": half}) == 2
    assert facts[0].home is known
    assert facts[1].home[0][:3] == ROW[:3] and facts[1].away
    assert not facts[2].home
    assert facts[3].home and not facts[3].away


def test_usage_starts_over_each_season():
    old = Result(2025, date(2026, 1, 1), "A", "B", 70, 60, False)
    new = Result(2026, date(2026, 12, 1), "A", "B", 70, 60, False)
    teams = player_usage([old, new, new], ["1", "2", "3"], {"1": BOX, "2": BOX})
    assert teams["A"].games == 1 and teams["A"].minutes == 150


def test_a_game_without_a_box_score_is_not_a_missed_game():
    m, five = Matchup(), [[f"{n} Smith", True, 30.0, 10.0, 0, 0] for n in ("Al", "Bo", "Cy")]
    for d, box in ((1, five), (2, []), (3, five)):
        m.record("A", "B", date(2026, 12, d), False, Facts(home=box, away=[]), 0.0)
    assert m.games["A"] == 2 and m.played["A"]["alsmith"] == [0, 1]
    assert m.games["B"] == 0 and m.last_day["B"] == date(2026, 12, 3)
