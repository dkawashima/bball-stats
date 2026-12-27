"""Fixtures are made up, shaped like NCAA.com responses."""
from datetime import date

import numpy as np
from fastapi.testclient import TestClient

from winprob import features, ncaa, service, train
from winprob.model import Model
from winprob.ratings import Ratings


def scoreboard(state="I", period="2nd", clock="5:00", home=60, away=55):
    team = lambda is_home, name, score: {"isHome": is_home, "nameShort": name,
                                         "score": score}
    return {"data": {"contests": [{
        "contestId": 1, "gameState": state, "currentPeriod": period,
        "contestClock": clock,
        "teams": [team(True, "Home U", home), team(False, "Away St", away)]}]}}


def state(margin, left, expected=3.0):
    return [margin, left, 0, expected, 0, 0, 0,
            features.prior_z(margin, left, expected)]


def p(margin, left, expected=3.0):
    return Model().predict([state(margin, left, expected)])[0]


PLAYS = [[1, "20:00", 0, 0, True, "A vs B (Home U gains possession)"],
         [1, "19:40", 0, 2, False, "C makes two point layup"],
         [1, "19:20", 0, 2, False, "C shooting foul (A draws the foul)"],
         [1, "19:20", 1, 2, True, "A makes regular free throw 1 of 2"],
         [1, "19:20", 1, 2, True, "A misses regular free throw 2 of 2"],
         [1, "19:18", 1, 2, False, "C defensive rebound"],
         [2, "05:00", -99, -99, False, "C turnover (bad pass)"],
         [2, "00:00", 60, 55, True, "End of 2nd."]]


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


def test_states_follow_possession_fouls_and_score():
    states = [s for _, s in features.game_states(PLAYS, 3.0)]
    at = features.NAMES.index
    assert [s[at("possession")] for s in states[:7]] == [1, 1, 1, 1, 0, -1, 1]
    assert states[3][at("away_fouls")] == 1
    assert states[6][at("away_fouls")] == 0  # reset at halftime
    assert states[6][at("margin")] == -1  # -99 means unknown: keep the last score


def test_training_rows():
    game = ncaa.parse_scoreboard(scoreboard(state="F"))[0]
    rows = train.game_rows(PLAYS, game, 3.0)
    assert len(rows) == 7  # the final buzzer is already decided
    game.home_score = 99  # play-by-play stops short of the final
    assert train.game_rows(PLAYS, game, 3.0) == []


def test_training_and_saved_model(tmp_path):
    rng = np.random.default_rng(0)
    x, y = [], []
    for _ in range(4000):
        margin, left = rng.integers(-20, 21), rng.uniform(1, 2400)
        x.append(state(margin, left))
        y.append(float(rng.random() < p(margin, left)))
    x, y = np.array(x), np.array(y)
    params = train.PARAMS | {"min_data_in_leaf": 50}
    model = train.train(x, y, 20, 2, params)
    assert train.brier(model.predict(x), y) < 0.2
    assert model.predict([state(8, 300)])[0] > 0.8


def test_tracker_scores_every_play():
    t = service.Tracker(Model())
    games = ncaa.parse_scoreboard(scoreboard())
    assert t.needs_plays(games[0])
    t.update(games, {"1": PLAYS[:-1]})
    probs = [q["home_win_prob"] for q in t.games["1"]["plays"]]
    assert len(probs) == 7 and probs[1] < probs[0]
    assert t.games["1"]["home_win_prob"] == probs[-1]
    done = ncaa.parse_scoreboard(scoreboard(state="F", period="FINAL", clock=""))
    t.update(done, {"1": PLAYS})
    assert t.games["1"]["plays"][-1]["home_win_prob"] == 1.0
    assert t.games["1"]["home_win_prob"] == 1.0
    assert not t.needs_plays(done[0])
    t.update(ncaa.parse_scoreboard(scoreboard(state="F", home=0, away=0)), {})
    assert t.games["1"]["home_win_prob"] is None


def test_scoreboard_only():
    t = service.Tracker(Model())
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
    g = ncaa.parse_scoreboard(scoreboard(state="F", home=90, away=60))[0]
    expected, strength = train.rate([(2024, None, g), (2025, None, g)], 0.1, 0.5)
    assert expected[0] == 3  # nothing known yet: home court only
    assert 3 < expected[1] < 3 + 0.2 * 25
    assert strength.ratings["Home U"] > 0 > strength.ratings["Away St"]
