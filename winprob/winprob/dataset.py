"""Join both play-by-play sources with pregame ratings into training rows."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import download, gamezone
from .features import decided, game_states
from .lineups import Lineups, Team, box_rows
from .strength import Result, home_cities, is_neutral


def same_games(old: list, results: list[Result]) -> dict[int, tuple[int, bool]]:
    """{index in old: (index in results, home and away swapped)}.

    The sources name teams differently, so match on date and score, and use the
    clear matches to learn which names go together."""
    by_score = defaultdict(list)
    for i, r in enumerate(results):
        by_score[r.day, r.home_score, r.away_score].append((i, False))
        by_score[r.day, r.away_score, r.home_score].append((i, True))

    def options(g):
        return [o for shift in (0, -1, 1) for o in by_score.get(
            (g.day + timedelta(days=shift), g.home_score, g.away_score), [])]

    def names(option):
        r = results[option[0]]
        return (r.away, r.home) if option[1] else (r.home, r.away)

    votes = Counter()
    for g in old:
        found = options(g)
        if len(found) == 1:
            home, away = names(found[0])
            votes[g.home, home] += 1
            votes[g.away, away] += 1
    alias, best = {}, Counter()
    for (mine, theirs), n in votes.items():
        if n > best[mine]:
            alias[mine], best[mine] = theirs, n
    matched = {}
    for i, g in enumerate(old):
        for option in options(g):
            home, away = names(option)
            if alias.get(g.home) == home and alias.get(g.away) == away:
                matched[i] = option
                break
    return matched


MIN_STATES = 50  # fewer means the play-by-play is mostly missing


@dataclass
class Game:
    season: int
    day: date
    source: str
    result: int  # index into the results list
    swapped: bool  # home and away are the other way round there
    home_won: bool
    who: Lineups
    plays: list


def usable(plays: list, home_score: int, away_score: int) -> bool:
    """The feed must reach the final score."""
    scores = [p[2:4] for p in plays if min(p[2] or 0, p[3] or 0) >= 0]
    return bool(scores) and tuple(scores[-1]) == (home_score, away_score)


def load_results(seasons: list[int], cache: Path,
                 until: date) -> tuple[list, list, dict]:
    """Every result in date order, the matching NCAA game ids, and home cities."""
    listed = download.download(seasons, cache, until, plays=False)
    cities = download.load_extra(cache, "cities")
    homes = home_cities([(g.home, cities.get(g.id, "")) for _, _, g in listed])
    results = [Result(s, day, g.home, g.away, g.home_score, g.away_score,
                      is_neutral(g.home, cities.get(g.id, ""), homes))
               for s, day, g in listed]
    return results, [g.id for _, _, g in listed], homes


def next_season(teams: dict[str, Team]) -> dict[str, Team]:
    return defaultdict(Team, {name: t.next_season() for name, t in teams.items()})


def load_games(results: list[Result], ids: list[str], cache: Path,
               old_data: Path | None) -> tuple[list[Game], dict[str, Team]]:
    """Games with usable play-by-play, and the last season's player usage."""
    games, covered = [], set()
    if old_data:
        teams = defaultdict(Team)
        for season in sorted({r.season for r in results}):
            teams = next_season(teams)
            old = gamezone.read_season(old_data, season)
            with ProcessPoolExecutor() as pool:
                old_boxes = list(pool.map(gamezone.box_scores,
                                          [g.plays for g in old], chunksize=100))
            order = sorted(range(len(old)), key=lambda i: old[i].day)
            old, old_boxes = [old[i] for i in order], [old_boxes[i] for i in order]
            match = same_games(old, [r for r in results if r.season == season])
            offset = next(i for i, r in enumerate(results) if r.season == season)
            for i, g in enumerate(old):
                boxes = old_boxes[i]
                if i in match and g.home_score != g.away_score:
                    index, swapped = match[i]
                    index += offset
                    covered.add(index)
                    if g.neutral:
                        results[index].neutral = True
                    games.append(Game(
                        season, g.day, "gamezone", index, swapped,
                        g.home_score > g.away_score,
                        Lineups(teams[g.home].copy(), teams[g.away].copy()), g.plays))
                teams[g.home].add(boxes[0])
                teams[g.away].add(boxes[1])
    boxes = download.load_extra(cache, "boxes")
    teams, season = defaultdict(Team), None
    for index, (r, game_id) in enumerate(zip(results, ids)):
        if r.season != season:
            teams, season = next_season(teams), r.season
        box = {s: box_rows(rows) for s, rows in boxes.get(game_id, {}).items()}
        if index not in covered:
            plays = download.load_plays(cache, game_id)
            if usable(plays, r.home_score, r.away_score):
                starters = lambda s: [p[0] for p in box.get(s, []) if p[1]]
                games.append(Game(
                    r.season, r.day, "ncaa", index, False,
                    r.home_score > r.away_score,
                    Lineups(teams[r.home].copy(), teams[r.away].copy(),
                            starters("home"), starters("away")), plays))
        if box:
            teams[r.home].add(box["home"])
            teams[r.away].add(box["away"])
    return games, teams


@dataclass
class Table:
    """One row per distinct undecided state."""
    x: np.ndarray
    y: np.ndarray  # 1 if the home team won
    game: np.ndarray  # index into the games list
    season: np.ndarray
    seconds: np.ndarray  # how long the state lasted, in regulation

    def where(self, mask: np.ndarray) -> "Table":
        return Table(self.x[mask], self.y[mask], self.game[mask],
                     self.season[mask], self.seconds[mask])


def game_rows(game: Game, pre) -> tuple[np.ndarray, np.ndarray]:
    """(states, seconds each one lasted)."""
    if game.swapped:
        pre = pre.swap()
    states, clock = [], []
    for i, state in game_states(game.plays, pre, game.who):
        period = game.plays[i][0]
        if not decided(period, state) and (not states or not np.array_equal(
                states[-1], state, equal_nan=True)):
            states.append(state)
            clock.append(state[1] if period <= 2 else 0)
    clock = np.minimum.accumulate(np.array(clock + [0], float))
    return np.array(states, dtype=np.float32), clock[:-1] - clock[1:]


def division_one(results: list) -> set[tuple[int, str]]:
    """(season, team) for Division I teams. The feed lists every game with a
    Division I team in it, so other teams show up only a few times."""
    count = Counter((r.season, t) for r in results for t in (r.home, r.away))
    most = Counter()
    for (season, _), n in count.items():
        most[season] = max(most[season], n)
    return {k for k, n in count.items() if n >= most[k[0]] / 3}


def build(games: list[Game], views: list) -> Table:
    with ProcessPoolExecutor() as pool:
        parts = list(pool.map(game_rows, games, [views[g.result] for g in games],
                              chunksize=100))
    kept = [i for i, (x, _) in enumerate(parts) if len(x) >= MIN_STATES]
    sizes = [len(parts[i][0]) for i in kept]
    column = lambda values, kind: np.repeat(np.array(values, kind), sizes)
    return Table(np.concatenate([parts[i][0] for i in kept]),
                 column([games[i].home_won for i in kept], float),
                 column(kept, int),
                 column([games[i].season for i in kept], int),
                 np.concatenate([parts[i][1] for i in kept]))
