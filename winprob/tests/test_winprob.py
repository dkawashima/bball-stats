"""Uses synthetic data shaped like the ESPN feed, not real responses."""
import numpy as np
from fastapi.testclient import TestClient

from winprob import espn, service, train
from winprob.model import Model, features


def scoreboard(state="in", period=2, clock="5:00", home=60, away=55, odds=True):
    comp = {"competitors": [
        {"homeAway": "home", "score": str(home), "team": {"displayName": "Home U"}},
        {"homeAway": "away", "score": str(away), "team": {"displayName": "Away St"}},
    ]}
    if odds:
        comp["odds"] = [{"spread": -3.5}]
    return {"events": [{"id": "1", "competitions": [comp], "status": {
        "type": {"state": state}, "period": period, "displayClock": clock}}]}


def test_seconds_left():
    assert espn.seconds_left(0, "0:00") == 2400
    assert espn.seconds_left(1, "20:00") == 2400
    assert espn.seconds_left(2, "5:00") == 300
    assert espn.seconds_left(2, "42.5") == 42.5
    assert espn.seconds_left(3, "5:00") == 300  # overtime


def test_prior_behaves():
    m = Model()
    assert m.predict(0, 2400, 0) == 0.5
    assert m.predict(0, 2400, -7) > 0.5
    assert m.predict(5, 60) > m.predict(5, 1200) > 0.5
    assert m.predict(-1, 0, final=True) == 0.0


def test_tracker_keeps_spread_and_history():
    t = service.Tracker(Model())
    t.update(espn.parse_scoreboard(scoreboard()))
    t.update(espn.parse_scoreboard(scoreboard(clock="4:00", odds=False)))
    assert t.games["1"]["spread"] == -3.5
    assert len(t.games["1"]["history"]) == 2
    t.update(espn.parse_scoreboard(scoreboard(state="post", clock="0:00")))
    assert t.games["1"]["home_win_prob"] == 1.0


def test_fit_learns_that_leading_helps():
    rng = np.random.default_rng(0)
    rows, wins = [], []
    for _ in range(2000):
        margin, left = rng.integers(-20, 21), rng.uniform(1, 2400)
        rows.append(features(margin, left, 0))
        p = Model().predict(margin, left)
        wins.append(float(rng.random() < p))
    w = train.fit(np.array(rows), np.array(wins))
    assert Model(w.tolist()).predict(8, 300) > 0.8


def test_game_rows():
    play = lambda h, a: {"homeScore": h, "awayScore": a,
                         "period": {"number": 2}, "clock": {"displayValue": "1:00"}}
    rows = train.game_rows({"plays": [play(0, 2), play(70, 60)]}, -2.0)
    assert [r[1] for r in rows] == [1, 1]


def test_api(monkeypatch):
    async def idle():
        pass
    monkeypatch.setattr(service.tracker, "run", idle)
    service.tracker.update(espn.parse_scoreboard(scoreboard()))
    with TestClient(service.app) as client:
        assert client.get("/health").json()["ok"]
        assert 0.5 < client.get("/games").json()[0]["home_win_prob"] < 1
        assert client.get("/games/1").json()["history"]
        assert client.get("/games/nope").status_code == 404


def test_postponed_game_has_no_probability():
    t = service.Tracker(Model())
    t.update(espn.parse_scoreboard(scoreboard(state="post", home=0, away=0)))
    assert t.games["1"]["home_win_prob"] is None
