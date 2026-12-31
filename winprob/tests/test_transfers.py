import json
from datetime import date

from winprob import transfers
from winprob.matchup import Facts, Matchup

row = lambda name, minutes, points: [name, True, minutes, points] + [0.0] * 11


def test_totals_keep_regulars_and_drop_names_used_twice():
    games = [{"A": [row("John Longname", 30, 20), row("Short Bo", 30, 5), row("Rare Playerson", 10, 9)],
              "B": [row("Same Fellow", 30, 10)], "C": [row("Same Fellow", 30, 12)]}] * 8
    out = transfers.totals(games)
    assert set(out) == {"johnlongname", "shortbo"}
    assert out["johnlongname"] == [240, 160.0]


def test_a_division_two_transfer_counts_like_any_other():
    low = {"2025": {"newguyjones": [900, 400.0], "oldhandsmith": [900, 400.0]}}
    box = lambda *names: [[n, True, 30.0, 10.0, 0, 0] for n in names]

    def brought(lower):
        m = Matchup()
        m.lower = lower
        m.new_season(2025)
        m.record("A", "B", date(2025, 12, 1), True, Facts(box("Old Hand Smith"), box("Q Other")), 0.0)
        m.new_season(2026)
        m.record("A", "B", date(2026, 11, 3), True, Facts(box("New Guy Jones"), box("Old Hand Smith")), 0.0)
        assert Matchup.from_dict(json.loads(json.dumps(m.to_dict()))).moved == m.moved
        return m._team("A", date(2026, 11, 9), [])[1], m._team("B", date(2026, 11, 9), [])[1]

    plain, known = brought({}), brought(low)
    assert plain[0] == 0 and known[0] > 1
    assert known[1] == plain[1]  # his own Division I numbers come first


def test_no_file_means_nobody(tmp_path):
    assert transfers.load(tmp_path) == {}
