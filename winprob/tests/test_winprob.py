"""Fixtures are made up, shaped like NCAA.com responses."""
from datetime import date

import numpy as np
from fastapi.testclient import TestClient

from winprob import dataset, features, ncaa, service, train
from winprob.dataset import Result
from winprob.gamezone import OldGame
from winprob.lineups import Floor, Lineups, Team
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
         [1, "19:20", 0, 2, False, "C shooting foul (A draws the foul)"],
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


def test_swapping_teams_gives_the_opposite_answer():
    x = np.array([s for _, s in features.game_states(PLAYS[:-1], PRE)])
    assert np.array_equal(features.flip(features.flip(x)), x, equal_nan=True)
    assert np.allclose(Model().predict(x) + Model().predict(features.flip(x)), 1)


def test_lineups():
    team = Team()
    for _ in range(2):
        team.add([[f"Player {c}", True, 30, 12] for c in "ABCDE"]
                 + [["Bench Guy Jr.", False, 50, 5]])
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
    model = train.train(t, 20, 2, train.PARAMS | {"min_data_in_leaf": 50})
    assert train.brier(model.predict(t.x), t.y) < 0.2
    team = Team()
    team.add([["A B", True, 200, 50]])
    Bundle(model, Strength(), {"Home U": "Town, ST"}, {"Home U": team}).save(tmp_path)
    loaded = Bundle.load(tmp_path)
    assert np.allclose(loaded.model.predict(t.x), model.predict(t.x))
    assert loaded.teams["Home U"].share("ab") == 5.0
    assert loaded.cities == {"Home U": "Town, ST"}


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
    t = service.Tracker(Bundle(cities={"Home U": "Town, ST"}))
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
