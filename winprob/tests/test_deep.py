"""The second win model and the wording of Kalshi's plays."""
from pathlib import Path

import numpy as np
import pytest

from winprob import feeds
from winprob.deep import (BASKET, DEAD_BALL, DEF_REBOUND, OFF_REBOUND, STEAL, DeepModel, Z,
                          states)
from winprob.features import AT
from winprob.lineups import Lineups
from winprob.strength import Pregame

GAME = [
    [1, "20:00", 0, 0, True, "Jump Ball won by A"],
    [1, "19:40", 2, 0, True, "Al Ames makes layup"],
    [1, "19:20", 2, 0, False, "Bo Burr turnover"],
    [1, "19:20", 2, 0, True, "Cy Cole Steal."],
    [1, "19:05", 2, 0, True, "Al Ames misses jumper"],
    [1, "19:02", 2, 0, True, "Cy Cole Offensive Rebound."],
    [1, "18:50", 2, 0, True, "Al Ames misses three point jumper"],
    [1, "18:47", 2, 0, False, "Bo Burr Defensive Rebound."],
    [1, "18:30", 2, 0, False, "Bo Burr turnover (out of bounds)"],
    [2, "19:50", 2, 0, False, "Dan Dorn misses jumper"],
    [2, "0:20", 2, 0, True, "Cy Cole Defensive Rebound."],
]


def view():
    p = Pregame(expected=1.0, total=145.0, doubt=5.0, neutral=False)
    p.use_line(3.0)
    return p


@pytest.fixture(scope="module")
def model():
    m = DeepModel.load(Path(__file__).parents[1] / "models" / "deep")
    if m is None:
        pytest.skip("no trained model here")
    return m


def test_it_knows_how_each_possession_began():
    _, z, *_ = states(GAME, view(), Lineups())
    assert list(z[:9, Z["start"]].astype(int))[1:] == [
        BASKET, DEAD_BALL, STEAL, STEAL, OFF_REBOUND, OFF_REBOUND, DEF_REBOUND, DEAD_BALL]
    assert list(z[[1, 3, 7], Z["pos"]]) == [-1, 1, -1]
    assert z[3, Z["prev_pts"]] == 0


def test_the_side_that_lost_the_tip_starts_the_second_half():
    x, z, *_ = states(GAME, view(), Lineups())
    assert (z[:9, Z["arrow"]] == -1).all()
    assert (z[9:, Z["arrow"]] == 1).all()  # used, so it turned around


def test_nothing_later_changes_an_earlier_state():
    whole = states(GAME, view(), Lineups())
    for n in range(1, len(GAME) + 1):
        part = states(GAME[:n], view(), Lineups())
        for a, b in zip(part, whole):
            np.testing.assert_array_equal(a[-1], b[n - 1])


def test_both_benches_add_up_to_one(model):
    x, z, bags, period, clock, line, recent = states(GAME, view(), Lineups())
    from winprob.deep import OTHER_LINE, flip_x, flip_z
    turned = bags.reshape(len(bags), -1, 2)[:, :, ::-1].reshape(bags.shape)
    other = -recent[:, [1, 0, 3, 2, 4, 6, 5]]
    other[:, [0, 1, 2, 3, 5, 6]] *= -1
    for n in (4, 9, 11):
        cut = lambda *v: tuple(a[:n] for a in v)
        ours = model.log_odds(cut(x, z, bags, period, clock, line, recent))
        theirs = model.log_odds(cut(flip_x(x), flip_z(z), turned, period, clock,
                                    line * OTHER_LINE, other))
        # Rounding can fall on either side of a tree's split.
        assert ours == pytest.approx(-theirs, abs=0.01)


def test_up_two_with_the_ball_at_the_end_is_nearly_won(model):
    ahead = model.predict(GAME, view(), Lineups())
    without = model.predict(GAME[:-1] + [[2, "0:20", 2, 0, False,
                                          "Bo Burr Offensive Rebound."]], view(), Lineups())
    assert ahead > 0.88 and without < ahead - 0.05


def test_saved_and_loaded_the_same(model, tmp_path):
    model.save(tmp_path)
    again = DeepModel.load(tmp_path)
    assert again.predict(GAME, view(), Lineups()) == pytest.approx(
        model.predict(GAME, view(), Lineups()), abs=1e-6)


def test_kalshi_wording():
    assert feeds.kalshi_text("turnover", "TCU turnover.") == "TCU turnover (steals)."
    assert feeds.kalshi_text("turnover", "TCU turnover, stolen by J.Orr.") == \
        "TCU turnover (steals)."
    same = "TCU turnover (out of bounds)."
    assert feeds.kalshi_text("turnover", same) == same
    tip = {"event_type": "jump", "clock": "20:00", "home_points": 0, "away_points": 0,
           "description": "Tip-off.", "attribution": "h"}
    rows, _ = feeds.kalshi_plays({"pbp": {"periods": [
        {"period_number": 1, "events": [tip]}]}}, "h")
    _, z, *_ = states(rows, view(), Lineups())
    assert z[0, Z["arrow"]] == -1


def test_espn_adds_detail_but_not_plays_kalshi_lacks():
    kalshi = [[1, "19:40", 2, 0, True, "A.Ames makes a two-point shot."],
              [1, "19:21", 2, 0, False, "BB turnover (steals)."],
              [1, "19:06", 2, 0, True, "AA misses a two-point shot."]]
    out = feeds.filled(kalshi, GAME[:7])
    assert [r[5] for r in out] == ["Al Ames makes layup", "Bo Burr turnover",
                                   "Cy Cole Steal.", "Al Ames misses jumper"]
    assert [r[1] for r in out] == ["19:40", "19:21", "19:21", "19:06"]
    assert feeds.filled(kalshi, []) == kalshi
    x, z, *_ = states(out, view(), Lineups())
    assert z[-1, Z["h_rim"]] == 1 and x[-1, AT["margin"]] == 2


@pytest.mark.parametrize("words,clock", [
    ("Personal foul committed by Bo Burr.", "10:00"), ("Shooting foul.", "9:57"),
    ("Shooting foul.", "10:01")])
@pytest.mark.parametrize("fouls", [0, 7, 10])
def test_a_foul_on_a_made_basket_brings_one_free_throw(words, clock, fouls):
    before = [[1, f"12:{30 - i}", 0, 0, False, f"Personal foul committed by P{i} Q."]
              for i in range(fouls)]
    plays = [*before, [1, "11:00", 0, 0, False, "Bo Burr misses jumper"],
             [1, "10:58", 0, 0, True, "Cy Cole Defensive Rebound."],
             [1, "10:00", 2, 0, True, "Al Ames makes layup"], [1, clock, 2, 0, False, words]]
    x, z, *_ = states(plays, view(), Lineups())
    assert (z[-1, Z["shots"]], z[-1, Z["one_one"]]) == (1, 0)
    x, z, *_ = states([*plays, [1, clock, 3, 0, True, "Al Ames makes free throw"]],
                      view(), Lineups())
    assert (z[-1, Z["shots"]], z[-1, Z["pos"]]) == (0, -1)
    assert z[-1, Z["prev_pts"]] == 3  # one trip, not two


def test_a_foul_long_after_a_basket():
    basket = [1, "10:00", 2, 0, True, "Al Ames makes layup"]
    # The other team has the ball, so a shooting foul by it can only belong to the basket.
    late = [basket, [1, "9:48", 2, 0, False, "Shooting foul."]]
    assert states(late, view(), Lineups())[1][-1, Z["shots"]] == 1
    between = [basket, [1, "9:50", 2, 0, False, "Bo Burr turnover"],
               [1, "9:40", 2, 0, False, "Shooting foul."]]
    assert states(between, view(), Lineups())[1][-1, Z["shots"]] == 2


def after(*plays):
    _, z, *_ = states([[1, "10:00", 0, 0, True, "Cy Cole Defensive Rebound."], *plays],
                      view(), Lineups())
    return z[-1, Z["shots"]], z[-1, Z["pos"]]


def test_technical_fouls():
    foul = [1, "9:50", 0, 0, True, "Technical foul."]
    one = [1, "9:50", 0, 1, False, "Bo Burr makes free throw."]
    two = [1, "9:50", 0, 2, False, "Bo Burr makes free throw."]
    assert after(foul) == (-2, -1)
    assert after(foul, foul) == (-2, -1)  # listed twice
    assert after(foul, one) == (-1, -1)
    assert after(foul, one, two) == (0, 1)  # whoever had the ball keeps it
    assert after(foul, [1, "9:50", 0, 1, False, "Bo Burr makes free throw 1 of 1."]) == (0, 1)
    assert after(foul, [1, "9:50", 0, 0, False, "Technical foul."]) == (0, 1)  # they cancel
    # On top of a shooting foul: two shots each way, in either order.
    shooting = [1, "9:50", 0, 0, False, "Shooting foul."]
    ours = [[1, "9:50", n, 0, True, f"Al Ames makes free throw {n} of 2."] for n in (1, 2)]
    assert after(shooting, foul) == (2, 1)
    assert after(shooting, foul, *ours) == (-2, -1)
    assert after(shooting, foul, one, two) == (2, 1)


def test_shots_listed_in_the_wrong_order():
    foul = [1, "9:50", 0, 0, False, "Shooting foul."]
    trip = [[1, "9:50", n - 1, 0, True, f"Al Ames makes free throw {n} of 2"] for n in (2, 1)]
    assert after(foul, *trip) == (0, -1)
    assert after(foul, *trip, foul) == (2, 1)
    assert after(foul, *trip, foul, trip[1]) == (1, 1)


def test_espn_wording_does_not_hide_a_shooting_foul():
    kalshi = [[1, "9:50", 0, 0, False, "Shooting foul."], [1, "9:30", 0, 0, False, "BB misses a two-point shot."]]
    espn = [[1, "9:50", 0, 0, False, "Personal foul committed by Bo Burr."]]
    assert feeds.filled(kalshi, espn) == kalshi
    # An offensive foul is a personal foul on ESPN, not a second one.
    kalshi[0][5] = "Offensive foul."
    assert feeds.filled(kalshi, espn) == kalshi


def test_a_name_is_not_a_foul():
    from winprob.possession import TeamFouls
    fouls = TeamFouls()
    fouls.play(1, "al foulland makes layup")
    assert fouls.count == {1: 0, -1: 0}
    fouls.play(1, "personal foul committed by al foulland.")
    fouls.play(-1, "bo burr makes free throw 1st of 1-and-1.")
    assert fouls.count == {1: 7, -1: 0}


def test_kalshi_may_list_the_teams_the_other_way_round():
    markets = [{"ticker": t, "custom_strike": {"basketball_team": t.lower()}} for t in "AB"]
    tickers = {"home": "A", "away": "B"}
    assert feeds.flipped({"home_team_id": "b"}, tickers, markets)
    assert not feeds.flipped({"home_team_id": "a"}, tickers, markets)
    assert not feeds.flipped({}, tickers, [{"ticker": "A"}, {"ticker": "B"}])
    assert feeds.flip([[1, "9:50", 3, 5, True, "x"], [1, "9:40", 3, 5, None, "y"]]) == [
        [1, "9:50", 5, 3, False, "x"], [1, "9:40", 5, 3, None, "y"]]
    live = feeds.flip_live({"home_points": 3, "away_points": 5, "possession": "home", "x": 1})
    assert live == {"home_points": 5, "away_points": 3, "possession": "away", "x": 1}


def test_a_star_who_stops_showing_up_is_noticed():
    from winprob import habits
    from winprob.lineups import Team
    home, away = Team(), Team()
    for _ in range(5):
        home.add([["Al Ames", True, 35, 20, 4, 5], ["Cy Cole", True, 30, 8, 2, 4],
                  ["Ed East", False, 135, 1, 0, 0]])
        away.add([["Bo Burr", True, 35, 15, 1, 2], ["Dan Dorn", True, 165, 30, 1, 2]])
    seen = habits.follow(GAME, Lineups(home, away))
    at = lambda i, n: seen[i][habits.R[n]]
    assert at(6, "quiet_h") < 100  # Ames has just missed a three
    assert at(10, "quiet_h") > 900  # and has not been heard of for most of a half
    assert at(0, "close_ft_h") == pytest.approx(
        sum(home.ft_percentage(n) for n in ("alames", "cycole", "edeast")) / 3)


def test_names_in_every_wording():
    from winprob.habits import names
    assert names("Al Ames makes layup (Cy Cole assists)") == ["alames", "cycole"]
    assert names("Personal foul committed by Bo Burr.") == ["boburr"]
    assert names("Cy Cole Offensive Rebound.") == ["cycole"]
    assert names("Bo Burr turnover (Al Ames steals)") == ["boburr"]
    assert names("Cy Cole steals") == ["cycole"]
    assert names("Official timeout") == []
