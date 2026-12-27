"""Past seasons from ESPN's play-by-play, for training only (never live).

Reads the season files that sportsdataverse publishes at
https://github.com/sportsdataverse/sportsdataverse-data/releases. Their seasons
are named by the year they end in; here, as everywhere, by the year they start.
Teams are identified by ESPN's id until dataset.py learns their NCAA.com names.
"""
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq

from .gamezone import OldGame
from .lineups import production

FIRST = 2015  # first season with the 30-second shot clock
FOUL_ON = re.compile(r"^(Technical )?Foul on (.+?)\.?$", re.I)
SUB = re.compile(r"^(.+?) subbing (in|out) for (.+)$")
MADE, MISSED = re.compile(r"\bmade "), re.compile(r"\bmissed ")
SKIP = ("Block Shot", "Dead Ball Rebound", "End Period", "End Game",
        "OfficialTVTimeOut")
BOX = ["points", "field_goals_attempted", "field_goals_made",
       "free_throws_attempted", "free_throws_made", "offensive_rebounds",
       "rebounds", "assists", "steals", "blocks", "turnovers", "fouls"]


def table(folder: Path, kind: str, season: int, columns: list) -> dict:
    return pq.read_table(Path(folder) / f"{kind}_{season + 1}.parquet",
                         columns=columns).to_pydict()


def wording(kind: str, text: str) -> str:
    """The wording used by the other sources."""
    text = text.replace("\n", " ").strip()
    if m := FOUL_ON.match(text):
        return f"{m[1] or 'Personal '}foul committed by {m[2]}."
    if m := SUB.match(text):
        return f"Subbing {m[2]} for {m[3]}-{m[1]}"
    if "TimeOut" in kind:
        return f"{text} (timeout)"
    if kind == "Steal":
        return f"{text.removesuffix('.').removesuffix(' Steal')} steals"
    text = MADE.sub("makes ", MISSED.sub("misses ", text))  # some have no name
    return text.replace(" Free Throw", " free throw")


def schedule(folder: Path, season: int) -> list[OldGame]:
    """Every final result, without plays."""
    d = table(folder, "mbb_schedule", season, [
        "game_id", "game_date", "home_id", "away_id", "home_score", "away_score",
        "neutral_site", "status_type_completed"])
    out = {}
    for i, game in enumerate(d["game_id"]):
        home, away = d["home_score"][i], d["away_score"][i]
        if d["status_type_completed"][i] and home and away and home != away:
            out[game] = OldGame(season, d["game_date"][i], str(d["home_id"][i]),
                                str(d["away_id"][i]), int(home), int(away),
                                bool(d["neutral_site"][i]), [], game)
    return sorted(out.values(), key=lambda g: g.day)


def details(folder: Path, season: int) -> dict:
    """{game id: (city, whether it is a conference game, home and away conference)}"""
    d = table(folder, "mbb_schedule", season, [
        "game_id", "venue_address_city", "venue_address_state",
        "conference_competition", "home_conference_id", "away_conference_id"])
    return {g: (f"{c}, {s}" if c and s else "", bool(k), h, a)
            for g, c, s, k, h, a in zip(*d.values())}


def threes(folder: Path, season: int) -> dict:
    """{(game id, "home" or "away"): shooting totals for matchup.shooting_luck()}"""
    d = table(folder, "player_box", season, [
        "game_id", "home_away", "three_point_field_goals_made",
        "three_point_field_goals_attempted", "free_throws_made", "free_throws_attempted"])
    out = defaultdict(lambda: dict.fromkeys(
        ("three_made", "three_taken", "ft_made", "ft_taken"), 0))
    for game, side, *stats in zip(*d.values()):
        for name, value in zip(("three_made", "three_taken", "ft_made", "ft_taken"), stats):
            out[game, side][name] += value or 0
    return out


def add_plays(folder: Path, season: int, games: list[OldGame]) -> None:
    wanted = {g.id: g for g in games}
    d = table(folder, "play_by_play", season, [
        "game_id", "period_number", "clock_display_value", "home_score",
        "away_score", "team_id", "home_team_id", "type_text", "text"])
    for game, period, clock, home, away, team, home_team, kind, text in zip(*d.values()):
        g = wanted.get(game)
        if g is None or not text or kind in SKIP:
            continue
        by_home = None if team is None else team == home_team
        g.plays.append([period, clock, home, away, by_home, wording(kind, text)])


def boxes(folder: Path, season: int) -> dict:
    """{game id: {"home": rows for lineups.Team.add(), "away": ...}}"""
    d = table(folder, "player_box", season,
              ["game_id", "home_away", "athlete_display_name", "starter", "minutes"] + BOX)
    out = defaultdict(lambda: {"home": [], "away": []})
    for game, side, name, starter, minutes, *stats in zip(*d.values()):
        if name and minutes and side in ("home", "away"):
            stats = [s or 0 for s in stats]
            out[game][side].append([name, bool(starter), float(minutes),
                                    production(*stats), stats[4], stats[3]])
    return out
