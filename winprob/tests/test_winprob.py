"""Fixtures are made up, shaped like NCAA.com responses."""
from datetime import date

import numpy as np
from fastapi.testclient import TestClient

from winprob import ncaa, service, train
from winprob.model import Model, features
from winprob.ratings import Ratings


def scoreboard(state="I", period="2nd", clock="5:00", home=60, away=55):
    team = lambda is_home, name, score: {"isHome": is_home, "nameShort": name,
                                         "score": score}
    return {"data": {"contests": [{
        "contestId": 1, "gameState": state, "currentPeriod": period,
        "contestClock": clock,
        "teams": [team(True, "Home U", home), team(False, "Away St", away)]}]}}


def test_seconds_left():
    assert ncaa.seconds_left("pre", "", "") == 2400
    assert ncaa.seconds_left("in", "1st", "20:00") == 2400
    assert ncaa.seconds_left("in", "HALFTIME", "") == 1200
    assert ncaa.seconds_left("in", "2nd", "05:00") == 300
    assert ncaa.seconds_left("in", "2nd", ":42.5") == 42.5
    assert ncaa.seconds_left("in", "2OT", "3:00") == 180
    assert ncaa.seconds_left("in", "??", "") is None


def test_prior_behaves():
    m = Model()
    assert m.predict(0, 2400) > 0.5  # home court
    assert m.predict(5, 60) > m.predict(5, 1200) > 0.5
    assert m.predict(-1, 0, final=True) == 0.0


def test_tracker_scores_every_play():
    t = service.Tracker(Model())
    plays = [[1, "20:00", 0, 0, True, "Jump ball"], [1, "19:40", 0, 2, False, "Layup"],
             [2, "05:00", -99, -99, None, "bad row"], [2, "05:00", 60, 55, True, "Foul"]]
    games = ncaa.parse_scoreboard(scoreboard())
    assert t.needs_plays(games[0])
    t.update(games, {"1": plays})
    probs = [p["home_win_prob"] for p in t.games["1"]["plays"]]
    assert len(probs) == 3 and probs[1] < probs[0] < probs[2]
    # Unreadable scoreboard clock: fall back to the latest play.
    t.update(ncaa.parse_scoreboard(scoreboard(period="??")), {})
    assert t.games["1"]["home_win_prob"] == probs[-1]
    done = ncaa.parse_scoreboard(scoreboard(state="F", period="FINAL", clock=""))
    t.update(done, {"1": plays})
    assert t.games["1"]["home_win_prob"] == 1.0
    assert not t.needs_plays(done[0])
    t.update(ncaa.parse_scoreboard(scoreboard(state="F", home=0, away=0)), {})
    assert t.games["1"]["home_win_prob"] is None


def test_fit_learns_that_leading_helps():
    rng = np.random.default_rng(0)
    rows, wins = [], []
    for _ in range(2000):
        margin, left = rng.integers(-20, 21), rng.uniform(1, 2400)
        rows.append(features(margin, left))
        wins.append(float(rng.random() < Model().predict(margin, left)))
    x, y = np.array(rows), np.array(wins)
    w = train.fit(x, y).tolist()
    assert Model(w).predict(8, 300) > 0.8
    assert train.log_loss(Model(), x, y) < 0.6


def test_game_rows():
    play = lambda h, a: {"clock": "01:00", "homeScore": h, "visitorScore": a}
    pbp = {"data": {"playbyplay": {"periods": [
        {"periodNumber": 2, "playbyplayStats": [play(0, 2), play(60, 55)]}]}}}
    plays = ncaa.parse_plays(pbp)
    game = ncaa.parse_scoreboard(scoreboard(state="F"))[0]
    assert [r[1] for r in train.game_rows(plays, game)] == [1, 1]
    game.home_score = 99  # play-by-play stops short of the final
    assert train.game_rows(plays, game) == []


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
    service.tracker.update(ncaa.parse_scoreboard(scoreboard()),
                           {"1": [[2, "05:00", 60, 55, True, "Foul"]]})
    with TestClient(service.app) as client:
        assert client.get("/health").json()["ok"]
        assert 0.5 < client.get("/games").json()[0]["home_win_prob"] < 1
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
    assert r.expected_margin("Nobody", "St. John's", date(2026, 1, 9)) == 3


def test_stronger_team_starts_higher():
    m = Model()
    assert m.predict(0, 2400, expected=10) > m.predict(0, 2400) > 0.5


def test_pregame_probability_sets_the_starting_point(tmp_path):
    (tmp_path / "pregame-miya.csv").write_text(
        "date,home,away,home_win_prob\n2026-01-09,Home St.,Away,80%\n")
    r = Ratings(tmp_path)
    day = date(2026, 1, 9)
    expected = r.expected_margin("Home St.", "Away", day)
    assert abs(Model().predict(0, 2400, expected=expected) - 0.8) < 1e-9
    assert r.expected_margin("Away", "Home St.", day) == -expected


def test_strength_uses_only_earlier_results():
    g = ncaa.parse_scoreboard(scoreboard(state="F", home=90, away=60))[0]
    expected, strength = train.rate([(2024, None, g), (2025, None, g)], 0.1, 0.5)
    assert expected[0] == 3  # nothing known yet: home court only
    assert 3 < expected[1] < 3 + 0.2 * 25
    assert strength.ratings["Home U"] > 0 > strength.ratings["Away St"]
