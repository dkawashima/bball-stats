"""Fixtures are made up, shaped like NCAA.com responses."""
import asyncio
import base64
import json
import time
import zlib
from datetime import date, datetime, timezone

import numpy as np
import pytest
import websockets
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa
from fastapi.testclient import TestClient

from winprob import (dataset, espn, explain, fastcast, features, feeds, ncaa, recorder, stream,
                     service, train)
from winprob.dataset import Result
from winprob.features import AT, game_states
from winprob.gamezone import OldGame
from winprob.lineups import Floor, Lineups, Team
from winprob.matchup import EXTRAS, Facts, Matchup, walk
from winprob.model import Bundle, Model
from winprob.ratings import Ratings
from winprob.strength import Pregame, Strength, rate


def scoreboard(state="I", period="2nd", clock="5:00", home=60, away=55):
    team = lambda is_home, name, score: {"isHome": is_home, "nameShort": name,
                                         "score": score}
    return {"data": {"contests": [{
        "contestId": 1, "gameState": state, "currentPeriod": period,
        "contestClock": clock,
        "teams": [team(True, "Home U", home), team(False, "Away St", away)]}]}}


PRE = Pregame(expected=3.0, total=145.0, doubt=0.6, neutral=False)


def state(margin, left, expected=3.0):
    clock = f"{int(left) // 60}:{int(left) % 60:02}"
    pre = Pregame(expected, 145.0, 0.6, False)
    period = 2
    if left > 1200:
        period, clock = 1, f"{int(left - 1200) // 60}:{int(left - 1200) % 60:02}"
    play = [period, clock, 50 + max(margin, 0), 50 + max(-margin, 0), None, ""]
    return features.game_states([play], pre)[0][1]


def p(margin, left, expected=3.0):
    return Model().predict([state(margin, left, expected)])[0]


PLAYS = [[1, "20:00", 0, 0, True, "A vs B (Home U gains possession)"],
         [1, "19:40", 0, 2, False, "C makes two point layup"],
         [1, "19:20", 0, 2, True, "C shooting foul (A draws the foul)"],
         [1, "19:20", 1, 2, True, "A makes regular free throw 1 of 2"],
         [1, "19:20", 1, 2, True, "A misses regular free throw 2 of 2"],
         [1, "19:18", 1, 2, False, "C defensive rebound"],
         [1, "19:18", 1, 2, True, "Homers 30 second timeout"],
         [2, "05:00", -99, -99, False, "C turnover (bad pass)"],
         [2, "00:00", 60, 55, True, "End of 2nd."]]


def test_clock_formats():
    clocks = ("20:00:00", "5:00", ":42.5", "42.5", "42", "00:07", "x")
    assert [ncaa.clock_seconds(c) for c in clocks] == [1200, 300, 42.5, 42.5, 42, 7, None]


def test_seconds_left():
    assert ncaa.seconds_left("pre", "", "") == 2400
    assert ncaa.seconds_left("in", "1st", "20:00") == 2400
    assert ncaa.seconds_left("in", "HALFTIME", "") == 1200
    assert ncaa.seconds_left("in", "2nd", "05:00") == 300
    assert ncaa.seconds_left("in", "2nd", ":42.5") == 42.5
    assert ncaa.seconds_left("in", "2OT", "3:00") == 180
    assert ncaa.seconds_left("in", "??", "") is None


def test_formula_behaves():
    assert p(0, 2400) > 0.5  # home court
    assert p(5, 60) > p(5, 1200) > 0.5
    assert p(0, 2400, 10) > p(0, 2400, 3)


def test_states_follow_the_game():
    states = [s for _, s in features.game_states(PLAYS, PRE)]
    get = lambda i, name: states[i][features.AT[name]]
    assert [get(i, "possession") for i in range(8)] == [1, 1, 1, 1, 0, -1, -1, 1]
    assert get(3, "shots_coming") == 1 and get(4, "shots_coming") == 0
    assert get(3, "away_fouls") == 1
    assert get(6, "home_timeouts") == 3 and get(6, "away_timeouts") == 4
    assert get(7, "away_fouls") == 0  # reset at halftime
    assert get(7, "away_timeouts") == 3  # at most three carry over
    assert get(7, "margin") == -1  # -99 means unknown: keep the last score


def track(*plays, home=None):
    """Named inputs after the last of these plays."""
    states = features.game_states([list(p) for p in plays], PRE, Lineups(home=home))
    return dict(zip(features.NAMES, states[-1][1]))


def test_ncaa_fouls_belong_to_the_other_team():
    # NCAA lists a foul under the team that was fouled.
    s = track([2, "08:00", 50, 50, True, "C personal foul (A draws the foul)"])
    assert (s["home_fouls"], s["away_fouls"], s["possession"]) == (0, 1, 1)
    s = track([2, "08:00", 50, 50, True, "C offensive foul (A draws the foul)"],
              [2, "08:00", 50, 50, False, "C turnover (offensive foul)"])
    assert (s["away_fouls"], s["possession"]) == (1, 1)
    s = track([2, "08:00", 50, 50, True, "A turnover (lost ball)"],
              [2, "08:00", 50, 50, False, "A turnover (lost ball) (C steals)"])
    assert s["possession"] == -1


def test_free_throws_to_come():
    shooters = Team()
    shooters.add([["A", True, 200, 50, 95, 100]])
    foul = [2, "01:00", 50, 50, True, "C shooting foul (A draws the foul)"]
    s = track(foul, home=shooters)
    assert s["shots_coming"] == 2 and s["possession"] == 1
    assert 0.85 < s["shooter_pct"] < 0.95
    assert abs(s["points_coming"] - 2 * s["shooter_pct"]) < 1e-9
    assert np.isnan(s["shot_clock"])
    # A made free throw has no play of its own: the score goes up.
    sub = "Subbing in for Home U-B"
    assert track(foul, [2, "01:00", 51, 50, True, sub])["shots_coming"] == 1
    s = track(foul, [2, "01:00", 51, 50, True, sub], [2, "01:00", 52, 50, True, sub])
    assert (s["shots_coming"], s["possession"], s["after_basket"]) == (0, -1, -1)
    s = track([2, "01:00", 52, 50, True, "A makes two point layup"],
              [2, "01:00", 52, 50, True, "C shooting foul (A draws the foul)"])
    assert s["shots_coming"] == 1
    # The seventh foul of the half brings a one-and-one, the tenth two shots.
    foul = [2, "05:00", 50, 50, True, "C personal foul (A draws the foul)"]
    assert track(*[foul] * 6)["shots_coming"] == 0
    seven, ten = track(*[foul] * 7), track(*[foul] * 10)
    assert abs(seven["points_coming"] - (0.715 + 0.715 ** 2)) < 1e-9
    assert abs(ten["points_coming"] - 2 * 0.715) < 1e-9


def test_shot_clock():
    make = [1, "10:00", 2, 0, True, "A makes two point layup"]
    s = track(make)
    assert (s["shot_clock"], s["after_basket"]) == (30, -1)
    miss = [1, "09:40", 2, 0, False, "C misses two point layup"]
    assert track(make, [1, "09:45", 2, 0, False, "C 30 second timeout"])["shot_clock"] == 15
    s = track(make, miss, [1, "09:38", 2, 0, False, "C defensive rebound"])
    assert (s["shot_clock"], s["after_basket"], s["possession"]) == (20, 0, -1)
    s = track(make, miss, [1, "09:38", 2, 0, True, "B defensive rebound"])
    assert s["shot_clock"] == 30
    s = track([2, "00:12", 2, 0, True, "A makes two point layup"])
    assert s["shot_clock"] == 12  # never more than the game clock


def test_other_ncaa_wording():
    subs = [[1, "12:42", 8, 8, True, "Subbing in for St. John's (NY)-Will Lee"],
            [1, "12:42", 8, 8, False, "Subbing in for UCLA-Al Bo"]]
    s = track(*subs, [1, "12:39", 8, 8, False, "Defensive rebound by St. John's (NY)'s Will Lee"])
    assert s["possession"] == 1  # the name wins over the tag
    foul = [1, "12:28", 8, 8, True, "Personal Foul on UCLA's Al Bo (Will Lee draws the foul)"]
    shot = [1, "12:28", 9, 8, True, "Free Throw  by St. John's (NY)'s Will Lee"]
    s = track(*subs, foul, shot)
    assert (s["shots_coming"], s["possession"], s["home_fouls"]) == (1, 1, 0)
    s = track(*subs, foul, shot, [1, "12:28", 9, 8, True, "Free Throw MISSED by St. John's (NY)'s Will Lee"])
    assert (s["shots_coming"], s["possession"], s["away_fouls"]) == (0, 0, 1)


def test_similar_team_names():
    s = track([1, "12:42", 8, 8, True, "Subbing in for Iowa St.-A"],
              [1, "12:42", 8, 8, False, "Subbing in for Iowa-B"],
              [1, "12:39", 8, 8, True, "Defensive rebound by Iowa's B"])
    assert s["possession"] == -1


def test_score_out_of_order():
    s = track([1, "10:00", 5, 0, True, "A makes three point jump shot"],
              [1, "10:00", 2, 0, False, "C turnover (lost ball)"])
    assert s["margin"] == 5


def test_swapping_teams_gives_the_opposite_answer():
    x = np.array([s for _, s in features.game_states(PLAYS[:-1], PRE)])
    assert np.array_equal(features.flip(features.flip(x)), x, equal_nan=True)
    assert np.allclose(Model().predict(x) + Model().predict(features.flip(x)), 1)


def test_lineups():
    team = Team()
    for _ in range(2):
        team.add([[f"Player {c}", True, 30, 12, 9, 10] for c in "ABCDE"]
                 + [["Bench Guy Jr.", False, 50, 5, 0, 0]])
    floor = Floor([f"Player {c}" for c in "ABCDE"], home=team.players)
    minutes, value = floor.summary(1, team)
    assert abs(minutes - 5 * 0.75) < 1e-9 and value > 0
    floor.play("Subbing out for Home-U-Player A", 1)
    floor.play("Subbing in for Home-U-Bench Guy Jr.", 1)
    assert floor.summary(1, team)[1] < value
    floor.play("Substitution: Player A in for Bench Guy Jr..", 1)
    assert abs(floor.summary(1, team)[1] - value) < 1e-9
    assert np.isnan(floor.summary(-1, team)[0])  # nobody tracked for them


def test_training_rows():
    game = dataset.Game(2025, date(2026, 1, 9), "ncaa", 0, False, True,
                        Lineups(), PLAYS)
    x, seconds = dataset.game_rows(game, PRE)
    assert len(x) == 8  # the final buzzer is already decided
    assert list(seconds[:3]) == [20, 20, 0]
    assert dataset.usable(PLAYS, 60, 55) and not dataset.usable(PLAYS, 99, 55)


def test_games_match_across_sources():
    day = date(2022, 1, 5)
    results = [Result(2021, day, "St. Mary's (CA)", "BYU", 70, 60, False),
               Result(2021, day, "Duke", "UNC", 80, 75, False),
               Result(2021, date(2022, 1, 9), "Duke", "BYU", 66, 61, True)]
    old = [OldGame(2021, day, "Saint Mary's", "Brigham Young", 70, 60, False, []),
           OldGame(2021, day, "Duke", "North Carolina", 80, 75, False, []),
           OldGame(2021, date(2022, 1, 9), "Brigham Young", "Duke", 61, 66, True, [])]
    assert dataset.same_games(old, results) == {0: (0, False), 1: (1, False),
                                                2: (2, True)}


def test_training_and_saved_model(tmp_path):
    rng = np.random.default_rng(0)
    x, y = [], []
    for _ in range(3000):
        margin, left = int(rng.integers(-20, 21)), rng.uniform(1, 2400)
        x.append(state(margin, left))
        y.append(float(rng.random() < p(margin, left)))
    n = len(y)
    t = dataset.Table(np.array(x), np.array(y), np.arange(n), np.zeros(n), np.ones(n))
    model = train.train(t, 20, 2, train.PARAMS | {"min_data_in_leaf": 50}, 0.9)
    assert train.brier(model.predict(t.x), t.y) < 0.2
    team = Team()
    team.add([["A B", True, 200, 50, 8, 10]])
    Bundle(model, Strength(), Matchup({"Home U": "Town, ST"}), {"Home U": team}).save(tmp_path)
    loaded = Bundle.load(tmp_path)
    assert np.allclose(loaded.model.predict(t.x), model.predict(t.x))
    assert loaded.teams["Home U"].share("ab") == 5.0
    assert loaded.matchup.cities == {"Home U": "Town, ST"}


def test_tracker_scores_every_play():
    t = service.Tracker(Bundle())
    games = ncaa.parse_scoreboard(scoreboard())
    assert t.needs_plays(games[0])
    t.update(games, {"1": PLAYS[:-1]})
    probs = [q["home_win_prob"] for q in t.games["1"]["plays"]]
    assert len(probs) == 8 and probs[1] < probs[0]
    assert t.games["1"]["home_win_prob"] == probs[-1]
    done = ncaa.parse_scoreboard(scoreboard(state="F", period="FINAL", clock=""))
    t.update(done, {"1": PLAYS})
    assert t.games["1"]["plays"][-1]["home_win_prob"] == 1.0
    assert t.games["1"]["home_win_prob"] == 1.0
    assert not t.needs_plays(done[0])
    t.update(ncaa.parse_scoreboard(scoreboard(state="F", home=0, away=0)), {})
    assert t.games["1"]["home_win_prob"] is None


def test_neutral_court_removes_home_edge():
    t = service.Tracker(Bundle(matchup=Matchup({"Home U": "Town, ST"})))
    g = ncaa.parse_scoreboard(scoreboard())[0]
    at_home = t.pregame_view(g).expected
    t.cities["1"] = "Las Vegas, NV"
    assert t.pregame_view(g).neutral and t.pregame_view(g).expected < at_home


def test_scoreboard_only():
    t = service.Tracker(Bundle())
    t.update(ncaa.parse_scoreboard(scoreboard()), {})
    assert 0.5 < t.games["1"]["home_win_prob"] < 1
    t.update(ncaa.parse_scoreboard(scoreboard(period="??")), {})
    assert t.games["1"]["home_win_prob"] is None


def test_season_year(monkeypatch):
    seen = []
    monkeypatch.setattr(ncaa, "query",
                        lambda c, n, v: seen.append(v) or scoreboard())
    ncaa.fetch_scoreboard(None, date(2027, 1, 5))
    assert seen[0]["seasonYear"] == 2026


def test_api(monkeypatch):
    async def idle():
        pass
    monkeypatch.setattr(service.tracker, "run", idle)
    service.tracker.update(ncaa.parse_scoreboard(scoreboard()), {"1": PLAYS[:-1]})
    with TestClient(service.app) as client:
        assert client.get("/health").json()["ok"]
        assert 0 < client.get("/games").json()[0]["home_win_prob"] < 1
        assert client.get("/games/1").json()["plays"]
        assert client.get("/games/nope").status_code == 404


def test_ratings_use_only_earlier_snapshots(tmp_path):
    (tmp_path / "kp-2026-01-01.csv").write_text(
        "TeamName,AdjEM\nHome St.,20\nSt. John's,0\n")
    (tmp_path / "kp-2026-01-08.csv").write_text(
        "TeamName,AdjEM\nHome St.,30\nSt. John's,0\n")
    r = Ratings(tmp_path)
    assert r.get("Home St.", date(2026, 1, 1)) is None
    assert r.get("Home State", date(2026, 1, 8)) == 20
    assert r.get("Home St.", date(2026, 1, 9)) == 30
    assert r.expected_margin("Home St.", "St. John's", date(2026, 1, 9)) == 24
    assert r.expected_margin("Nobody", "St. John's", date(2026, 1, 9), 7.5) == 7.5


def test_pregame_probability_becomes_a_margin(tmp_path):
    (tmp_path / "pregame-miya.csv").write_text(
        "date,home,away,home_win_prob\n2026-01-09,Home St.,Away,80%\n")
    r = Ratings(tmp_path)
    day = date(2026, 1, 9)
    margin = r.expected_margin("Home St.", "Away", day)
    assert abs(margin - 11 * 0.8416) < 0.01
    assert r.expected_margin("Away", "Home St.", day) == -margin


def test_strength_uses_only_earlier_results():
    r = [Result(2025, date(2025, 11, d), "A", "B", 90, 60, False) for d in (5, 5, 9)]
    views, strength = rate(r)
    assert views[0].expected == views[1].expected == 3.3  # home court only
    assert views[2].expected > 4
    assert views[2].doubt < views[0].doubt
    assert strength.margin["A"] > strength.margin["B"]
    again = Strength.from_dict(strength.to_dict())
    assert abs(again.pregame("A", "B", True).expected
               - strength.pregame("A", "B", True).expected) < 0.01


def test_espn_wording():
    w = espn.wording
    assert w("PersonalFoul", "Foul on Al Bo.") == "Personal foul committed by Al Bo."
    assert "technical" in w("Technical Foul", "Technical Foul on Al Bo.").lower()
    assert w("MadeFreeThrow", "Al Bo missed Free Throw.") == "Al Bo misses free throw."
    assert w("MadeFreeThrow", " made Free Throw.") == "makes free throw."
    assert w("Substitution", "Al Bo subbing in for Duke") == "Subbing in for Duke-Al Bo"
    foul = [2, "05:00", 50, 50, False, w("PersonalFoul", "Foul on C D.")]
    shot = [2, "05:00", 51, 50, True, w("MadeFreeThrow", "Al Bo made Free Throw.")]
    s = track(foul, shot)
    assert (s["shots_coming"], s["away_fouls"]) == (1, 1)


def test_game_stats_count_repeated_plays_once():
    three = [1, "10:00", 3, 0, True, "A makes three point jump shot"]
    again = [1, "10:00", 3, 0, True, "A makes three point jumpshot (B assists)"]
    assert abs(track(three, again)["three_luck"] - 3 * (1 - 0.34)) < 1e-9
    s = track([1, "09:00", 0, 0, True, "A misses two point layup"],
              [1, "08:58", 0, 0, True, "B defensive rebound"],
              [1, "08:50", 0, 0, True, "B turnover (bad pass)"])
    assert s["rebound_edge"] == 1 and s["turnover_edge"] == -1


def test_foul_trouble():
    team = Team()
    team.add([["A", True, 40, 20, 0, 0], ["B", True, 160, 20, 0, 0]])
    plays = [[1, f"1{5 - i}:00", 0, 0, False, "A personal foul (C draws the foul)"]
             for i in range(3)]
    assert track(*plays, home=team)["foul_trouble"] < -1  # bad for the home team


def test_shapley_values_add_up():
    x = np.array([s for _, s in features.game_states(PLAYS[:-1], PRE)])
    model, y = Model(), np.ones(len(x))
    small = {k: explain.GROUPS[k] for k in ("score margin", "time left", "pace",
                                            "team strength and court",
                                            "possession and shot clock",
                                            "free throws to come")}
    full, explain.GROUPS = explain.GROUPS, small
    try:
        out = explain.per_group(model, x, y, x)
    finally:
        explain.GROUPS = full
    gap = out["knowing nothing"] - out["full model"]
    assert abs(sum(out[k] for k in small) - gap) < 1e-9
    grouped = [n for g in full.values() for n in g] + ["versus_expected", "prior_z"]
    assert sorted(grouped) == sorted(features.NAMES)


def test_pregame_adjustments_use_only_earlier_games():
    box = lambda names: [[n, i < 5, 30.0, 10.0, 0, 0] for i, n in enumerate(names)]
    a, b = "ABCDEF", "UVWXYZ"
    results = [Result(2025, date(2025, 11, d), "A", "B", 80, 60, False) for d in range(3, 9)]
    facts = [Facts(box(a), box(b)) for _ in results]
    facts[-1] = Facts(box("FBCDEA"), box(b))  # A comes off the bench tonight
    views, _ = rate(results)
    m = Matchup()
    rows = walk(results, facts, views, m)
    out = 2 + EXTRAS.index("starters_out")
    assert rows[-2][out] == 0 and rows[-1][out] > 0.5
    assert rows[1][2 + EXTRAS.index("home_record")] > 0
    assert rows[0][2 + EXTRAS.index("home_record")] == 0
    again = Matchup.from_dict(json.loads(json.dumps(m.to_dict())))
    args = ("A", "B", date(2025, 11, 12), False, "", list("FBCDE"), list(b[:5]))
    assert np.allclose(again.extras(*args), m.extras(*args), atol=0.05)


def test_live_foul_uses_the_bonus_when_nothing_follows():
    plays = [[2, f"{10 - i}:00", 40, 40, False, f"Personal foul committed by P{i}."]
             for i in range(10)]
    view = Strength().pregame("A", "B", True)
    shots = AT["shots_coming"]
    states = game_states(plays, view)
    assert states[-1][1][shots] == 2  # tenth foul: two shots
    assert game_states(plays[:3], view)[-1][1][shots] == 0


def test_no_input_depends_on_later_plays():
    """Whatever comes later, the numbers at a play must not move."""
    rng = np.random.default_rng(0)
    kinds = ["P{} makes layup", "P{} misses three point jumper", "P{} turnover",
             "P{} Defensive Rebound.", "P{} Offensive Rebound.",
             "Personal foul committed by P{}.", "P{} shooting foul (P1 draws the foul)",
             "P{} makes free throw 1 of 2", "P{} makes free throw", "P{} misses free throw",
             "Subbing in for Home-P{}", "Subbing out for Home-P{}", "Home 30 second timeout"]
    plays, score, left = [], [0, 0], 1200
    for _ in range(300):
        left = max(1, left - int(rng.integers(0, 8)))
        text, home = kinds[rng.integers(len(kinds))], bool(rng.integers(2))
        score[not home] += ("makes" in text) * (1 if "free" in text else 2)
        plays.append([2, f"{left // 60}:{left % 60:02}", *score, home,
                      text.format(rng.integers(8))])
    view = Strength().pregame("A", "B", True)
    whole = game_states(plays, view, Lineups(Team(), Team()))
    for i, state in whole:
        live = game_states(plays[:i + 1], view, Lineups(Team(), Team()))[-1][1]
        assert np.array_equal(state, live, equal_nan=True), plays[i]


def test_pregame_numbers_ignore_later_games():
    days = [date(2024, 12, 1), date(2025, 11, 5), date(2025, 11, 8), date(2025, 11, 11)]
    results = [Result(d.year, d, "A", "B", 80, 70, False) for d in days]
    box = lambda team: [[f"{team}{c}", True, 40.0, 10.0, 1, 2] for c in "abcde"]
    facts = [Facts(home=box("h"), away=box("w")) for _ in days]
    def pregame():
        views, _ = rate(results)
        return walk(results, facts, views, Matchup())[:2], views[1].expected
    rows, expected = pregame()
    for r, f in zip(results[2:], facts[2:]):
        r.home_score, f.home, f.away = 20, box("x"), box("y")
    again, expected_again = pregame()
    assert np.array_equal(rows, again) and expected == expected_again


def test_kalshi_plays_extend_espn_plays():
    espn_rows = [[1, "19:00", 2, 0, True, "Robbie Avila makes layup"]]
    data = {"pbp": {"periods": [{"period_number": 1, "events": [
        {"sequence": 9, "event_type": "threepointmade", "attribution": "h", "clock": "18:30",
         "home_points": 5, "away_points": 0, "wall_clock": 5,
         "description": "R.Avila makes a three-point shot."},
        {"sequence": 4, "event_type": "twopointmade", "attribution": "h", "clock": "19:01",
         "home_points": 2, "away_points": 0, "wall_clock": 1,
         "description": "R.Avila makes a two-point shot."}]}]}}
    rows, stamps = feeds.kalshi_plays(data, "h")
    assert stamps == [1, 5]
    out = feeds.merged(espn_rows, rows, {"robbieavila", "joesmith"})
    assert len(out) == 2 and out[1][5].startswith("robbieavila makes a three")
    assert out[1][:5] == [1, "18:30", 5, 0, True]


def test_kalshi_games_pair_by_name_and_day():
    game = {"start": 1000.0, "home": {"names": ["Michigan State", "Michigan St", ""]},
            "away": {"names": ["Iowa", "Iowa", ""]}}
    def market(event, name, when="1970-01-01T01:00:00Z"):
        return {"event_ticker": event, "ticker": f"{event}-{name}",
                "yes_sub_title": name, "occurrence_datetime": when}
    good = [market("E", "Michigan St."), market("E", "Iowa")]
    assert feeds.pair(game, good) == {"home": "E-Michigan St.", "away": "E-Iowa"}
    late = [market("F", "Michigan St.", "1970-01-03T01:00:00Z"),
            market("F", "Iowa", "1970-01-03T01:00:00Z")]
    assert feeds.pair(game, late) is None
    assert feeds.asks({"orderbook_fp": {"no_dollars": [["0.3000", "5"], ["0.4000", "7"]]}}
                      ) == [[0.6, 7.0], [0.7, 5.0]]


def test_espn_push_payloads():
    patch = [{"op": "replace", "path": "/homeScore", "value": 3}]
    packed = base64.b64encode(zlib.compress(json.dumps(patch).encode())).decode()
    assert fastcast.unpack(json.dumps({"~c": 1, "pl": packed}))["pl"] == patch
    assert fastcast.unpack("0") == 0


def test_recording_only_keeps_changes_and_replays(tmp_path):
    r = recorder.Recorder(None, tmp_path)
    a, b, c = ([1, f"{19 - i}:00", i, 0, True, "x"] for i in range(3))
    r.plays("g", "espn", [a, b], [1.0, 2.0])
    r.plays("g", "espn", [a, b], [1.0, 2.0])
    r.plays("g", "espn", [a, c], [1.0, 3.0])
    path, = tmp_path.iterdir()
    events = [json.loads(x) for x in path.read_text().splitlines()]
    assert [(e["keep"], e["rows"]) for e in events] == [(0, [a, b]), (1, [c])]


def test_betting_line_ignores_lines_set_during_the_game():
    book = lambda name, spread, close=None: {
        "provider": {"name": name}, "spread": spread,
        "homeTeamOdds": {"close": {"pointSpread": {"american": close}} if close else None}}
    live = book("ESPN Bet - Live Odds", 13.5)
    assert feeds.betting_line([book("A", -6.5), book("B", -7.5), live]) == 7
    assert feeds.betting_line([live]) is None and feeds.betting_line(None) is None
    assert feeds.betting_line([book("A", 2.0, "+3.5")], closing=True) == -3.5
    assert feeds.betting_line([book("A", 2.0)], closing=True) is None


def test_closing_line_is_the_pregame_view():
    t = service.Tracker(Bundle(Model([], 1.0), Strength(), Matchup()))
    g, = ncaa.parse_scoreboard(scoreboard(state="P", period="", clock=""))
    t.lines[frozenset((g.home, g.away))] = g.away, 4.5
    assert t.pregame_view(g).expected == -4.5


def test_market_line():
    assert feeds.market_line(0.51, 0.51) == 0
    line = feeds.market_line(0.81, 0.21)
    assert 8.5 < line < 9.5 and feeds.market_line(0.21, 0.81) == -line
    assert feeds.market_line(0.80, 0.40) is None  # nobody is really quoting
    assert feeds.market_line(0.99, 0.02) is None


def test_recorder_keeps_the_price_from_before_the_first_play(tmp_path):
    r = recorder.Recorder(None, tmp_path)
    game = {"id": "1", "state": "pre", "line": 3.0, "tipped": False}
    r.games["1"] = game
    game["market"] = 6.5, time.time()
    r.plays("1", "espn", [[1, "20:00", 0, 0, True, "Starting lineup - A. B"]], [0])
    assert game["line"] == 3.0
    r.plays("1", "espn", [[1, "20:00", 0, 0, True, "Jump Ball won by A"]], [0])
    assert game["line"] == 6.5
    game["market"] = 12.0, time.time()
    r.plays("1", "espn", [[1, "19:40", 2, 0, True, "A makes layup"]], [0])
    assert game["line"] == 6.5


def test_line_and_our_rating_are_both_inputs():
    view = Pregame(3.0, 145.0, 0.6, True)
    at = lambda v: game_states([[1, "20:00", 0, 0, None, ""]], v)[0][1]
    assert at(view)[AT["has_line"]] == at(view)[AT["line_minus_rating"]] == 0
    view.use_line(5.0)
    view.use_line(4.0)  # a newer line; our own number stays 3
    assert at(view)[AT["has_line"]] == 1 and at(view)[AT["line_minus_rating"]] == 1
    x = np.array([at(view)])
    swapped = np.array([at(view.swap())])
    for n in ("expected_margin", "line_minus_rating", "prior_z"):
        assert abs(swapped[0, AT[n]] - features.flip(x)[0, AT[n]]) < 1e-9


def test_a_flagrant_foul_brings_shots_and_the_ball():
    from winprob.possession import Ball
    for kind, after in (("Flagrant", 1), ("Shooting", -1)):
        ball = Ball()
        ball.play(300, -1, f"{kind} foul committed by B.", {1: 0, -1: 0}, 3)
        assert (ball.side, ball.shots) == (1, 2)
        ball.play(300, 1, "A makes free throw 1 of 2", {1: 1, -1: 0}, 0)
        ball.play(300, 1, "A makes free throw 2 of 2", {1: 1, -1: 0}, 0)
        assert (ball.side, ball.shots) == (after, 0)
    ball = Ball()  # the way NCAA.com lists it: only the score moves
    ball.play(300, -1, "Flagrant foul committed by B.", {1: 0, -1: 0}, 3)
    ball.play(290, 1, "A makes layup", {1: 2, -1: 0}, 0)
    assert ball.side == -1


def test_kalshi_live_score_says_who_made_each_play():
    def live(text, ball, home=10, away=8, n=7):
        return feeds.kalshi_live({
            "txodds_last_play_id": n, "last_play": text, "possession": ball, "period": 1,
            "period_remaining_time": "9:30", "home_points": home, "away_points": away}, (10, 8))
    assert live("X makes a two-point shot.", "away", 12) == (
        7, [1, "9:30", 12, 8, True, "X makes a two-point shot."])
    assert live("X makes free throw 1 of 2.", "away", 10, 9)[1][4] is False
    assert live("X misses a two-point shot.", "home")[1][4] is True
    assert live("X turnover.", "home")[1][4] is False
    row = live("Shooting foul on X.", "away")[1]
    assert row[4] is True and row[5] == "Shooting foul committed by X."
    assert live("Official timeout.", "home") == (7, None)
    assert live(None, None, 12, n=None) == (-1, [1, "9:30", 12, 8, True, ""])


def test_live_score_shows_a_play_until_the_play_by_play_has_it(tmp_path):
    from winprob.recorder import Recorder
    seen = []
    r = Recorder.__new__(Recorder)
    r.games, r.seen = {}, {}
    r.emit = lambda kind, **e: seen.append(e)
    g = {"id": "g", "feed": ([[1, "9:50", 10, 8, True, "a"]], [1]), "newest": 6}
    r.seen["g", "kalshi"] = g["feed"][0]
    live = {"txodds_last_play_id": 7, "last_play": "Y makes a two-point shot.",
            "possession": "away", "period": 1, "period_remaining_time": "9:30",
            "home_points": 12, "away_points": 8, "last_event_created_ts": 5}
    r.live_play(g, live)
    r.live_play(g, dict(live))
    assert len(seen) == 1 and seen[0]["keep"] == 1 and seen[0]["stamps"] == [5]
    r.live_play(g, live | {"last_play": "Y.Z makes a two-point shot."})
    assert seen[-1]["rows"] == [[1, "9:30", 12, 8, True, "Y.Z makes a two-point shot."]]
    r.live_play(g, live | {"txodds_last_play_id": 6})  # an old copy adds nothing
    assert len(seen) == 2
    # A game with scores but no plays has its own source.
    h = {"id": "h"}
    for points in (2, 2, 4):
        r.live_play(h, {"home_points": points, "away_points": 0, "period": 1,
                        "period_remaining_time": f"1{9 - points}:00"})
    assert [e["source"] for e in seen[2:]] == ["score", "score"]
    assert seen[-1]["rows"][0][2:5] == [4, 0, True]


def test_trades_are_recorded_once_and_only_for_our_games(tmp_path):
    now = time.time()

    def row(n, ticker, ago):
        when = datetime.fromtimestamp(now - ago, timezone.utc).isoformat()
        return {"trade_id": str(n), "ticker": ticker, "yes_price_dollars": "0.4400",
                "count_fp": "5.50", "taker_outcome_side": "no", "created_time": when}
    pages = [{"trades": [row(3, "HOME", 5), row(2, "NBA", 6)], "cursor": "more"}, None,
             {"trades": [row(4, "HOME", 4), row(3, "HOME", 5)], "cursor": "more"},
             {"trades": [row(2, "NBA", 6), row(1, "AWAY", 7)], "cursor": ""}]
    r = recorder.Recorder(None, tmp_path)
    r.games["g"] = {"id": "g", "state": "in", "tickers": {"home": "HOME", "away": "AWAY"}}

    async def get(url, params=None):
        return pages.pop(0)
    r.get = get
    asyncio.run(r.trades())  # Kalshi refuses the second page
    asyncio.run(r.trades())
    path, = tmp_path.iterdir()
    first, second = [json.loads(line)["rows"] for line in path.open()]
    assert [x[0] for x in first] == ["home"] and not pages
    assert [x[0] for x in second] == ["away", "home"]
    assert second[1][1:4] == [0.44, 5.5, "no"] and abs(second[1][4] - now + 4) < 0.01


def pem(key):
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption()).decode()


@pytest.mark.parametrize("squash", [str, lambda s: s.replace("\n", " "),
                                    lambda s: s.replace("\n", "\\n")])
def test_kalshi_keys_sign_however_they_were_pasted(squash):
    for key in (rsa.generate_private_key(65537, 2048), ed25519.Ed25519PrivateKey.generate()):
        h = stream.headers("me", stream.private_key(squash(pem(key))), 12.345)
        signed, text = base64.b64decode(h["KALSHI-ACCESS-SIGNATURE"]), b"12345GET" + stream.PATH.encode()
        if isinstance(key, rsa.RSAPrivateKey):
            key.public_key().verify(signed, text, padding.PSS(padding.MGF1(hashes.SHA256()), 32),
                                    hashes.SHA256())
        else:
            key.public_key().verify(signed, text)


def test_a_bad_key_does_not_stop_the_recorder(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("KALSHI_KEY_ID", "me")
    monkeypatch.setenv("KALSHI_PRIVATE_KEY", "-----BEGIN PRIVATE KEY-----SECRET-----END PRIVATE KEY-----")
    assert recorder.Recorder(None, tmp_path).key is None and "SECRET" not in caplog.text


def test_the_stream_feeds_the_recorder_and_drops_books_it_cannot_trust(tmp_path, monkeypatch):
    now = int(time.time() * 1000)

    def book(ticker, seq, no):
        return {"type": "orderbook_snapshot", "sid": 1, "seq": seq, "msg": {
            "market_ticker": ticker, "no_dollars_fp": [[no, "20.00"]]}}

    def change(seq, price, n):
        return {"type": "orderbook_delta", "sid": 1, "seq": seq, "msg": {
            "market_ticker": "HOME", "price_dollars": price, "delta_fp": n, "side": "no"}}

    def sold(name, block=False):
        return {"type": "trade", "sid": 2, "seq": 1, "msg": {
            "trade_id": name, "market_ticker": "HOME", "yes_price_dollars": "0.4400",
            "count_fp": "5.50", "taker_outcome_side": "no", "ts_ms": now,
            "is_block_trade": block}}
    asked, step = [], asyncio.Event

    async def main():
        gap = step()

        async def kalshi(ws):
            assert ws.request.headers["KALSHI-ACCESS-KEY"] == "me"
            asked.extend([json.loads(await ws.recv()), json.loads(await ws.recv())])
            for m in (book("HOME", 1, "0.4000"), book("AWAY", 2, "0.5800"), sold("a"),
                      sold("a"), sold("b", block=True), change(3, "0.4100", "7.00")):
                await ws.send(json.dumps(m))
            await gap.wait()
            await ws.send(json.dumps(change(5, "0.4100", "-7.00")))  # number 4 is missing
            await ws.wait_closed()
        async with websockets.serve(kalshi, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            monkeypatch.setattr(stream.listen, "__defaults__", (f"ws://127.0.0.1:{port}",))
            r = recorder.Recorder(None, tmp_path)
            r.key = "me", ed25519.Ed25519PrivateKey.generate()
            r.games["g"] = {"id": "g", "state": "in", "tickers": {"home": "HOME", "away": "AWAY"}}
            listening = asyncio.create_task(r.listen())
            for _ in range(200):
                await asyncio.sleep(0.01)
                if r.fresh and len(r.heard.get("HOME", [])) == 2:
                    break
            await r.pass_on()
            await r.prices()  # nothing left to ask for: this would fail without a client
            await r.trades()
            gap.set()
            for _ in range(200):
                await asyncio.sleep(0.01)
                if not r.heard:
                    break
            assert not r.heard and not r.streamed and r.errors == {"stream": 1}
            listening.cancel()
    asyncio.run(main())
    assert [a["params"]["channels"] for a in asked] == [["orderbook_delta"], ["trade"]]
    path, = tmp_path.iterdir()
    prices, trades = [json.loads(line) for line in path.open()]
    assert prices["home"] == [[0.59, 7], [0.6, 20]] and prices["away"] == [[0.42, 20]]
    assert trades["rows"] == [["home", 0.44, 5.5, "no", now / 1000]]


def test_a_missing_star_lowers_his_team_and_a_line_keeps_part_of_it():
    from winprob.strength import MISSING, Pregame
    names = ["Star", "Two", "Three", "Four", "Five", "Six", "Seven"]
    made = [22, 8, 8, 8, 8, 3, 3]
    box = lambda out=(): [[n, i < 5, 30.0 if i < 5 else 15.0, made[i], 0, 0]
                          for i, n in enumerate(names) if n not in out]
    m = Matchup()
    m.new_season(2025)
    for day in range(1, 7):
        for home, away in (("A", "B"),):
            m.record(home, away, date(2025, 12, day), True, Facts(box(), box()), 0.0)
    five, without = names[:5], names[1:6]
    assert m.available("A", "B", five, five) == 0
    out = m.available("A", "B", without, five)
    assert out < -3 and m.available("A", "B", five, without) == -out
    assert m.available("A", "B") == 0  # starters not announced yet
    # Once he has missed a game he counts as fully out, and coming back adds.
    m.record("A", "B", date(2025, 12, 8), True, Facts(box(["Star"]), box()), 0.0)
    assert m.available("A", "B", without, five) < out
    assert m.available("A", "B", five, five) > 0
    again = Matchup.from_dict(json.loads(json.dumps(m.to_dict())))
    assert again.available("A", "B", without, five) == m.available("A", "B", without, five)
    view = Pregame(2.0, 145.0, 0.3, True, available=out)
    view.use_line(4.0)
    assert view.expected == 4.0 + MISSING * out and view.rating == 2.0
    assert view.swap().expected == -view.expected


def test_a_clock_that_moves_before_the_play_is_kept(tmp_path):
    r = recorder.Recorder("mens-college-basketball", tmp_path)
    g = {"id": "1", "milestone": {"id": "m"}, "early": {}, "feed": ([], [])}
    live = {"period": 1, "period_remaining_time": "10:54", "possession": "home",
            "txodds_last_play_id": 5, "last_play": "Defensive rebound."}
    r.live_play(g, live)
    r.live_play(g, live | {"period_remaining_time": "10:30"})  # a shot, not named yet
    r.live_play(g, live | {"period_remaining_time": "10:30", "txodds_last_play_id": 6})
    rows = [json.loads(q) for f in tmp_path.glob("*.jsonl") for q in f.read_text().splitlines()]
    assert [(q["clock"], q["ball"]) for q in rows if q["kind"] == "clock"] == [("10:30", "home")]
