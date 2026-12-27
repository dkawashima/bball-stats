"""Who is on the floor, and how much they usually matter.

Each player gets a usual share of minutes and a production rate from earlier
games this season only. A team's five on the floor are then compared with the
team's own usual mix, because the team rating already covers overall quality.
"""
import re
from collections import defaultdict
from dataclasses import dataclass, field, replace

STARTER = re.compile(r"^starting lineup - (.+)$", re.I)
SWAP = re.compile(r"^substitution: (.+?) in for (.+?)\.?$", re.I)
SUB = re.compile(r"^subbing (in|out) for (.+)$", re.I)
SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b\.?$", re.I)
AVERAGE_FT = 0.715  # Division I free throw percentage
PRIOR_SHOTS = 25.0  # average free throws mixed into every player's percentage
PRIOR_GAMES = 3.0  # games of average form mixed into every player's numbers


def key(name: str) -> str:
    name = SUFFIX.sub("", name.strip().strip(".,").strip())
    return re.sub(r"[^a-z]", "", name.lower())


@dataclass
class Player:
    games: int = 0
    minutes: float = 0.0
    production: float = 0.0
    ft_made: float = 0.0  # free throws carry over between seasons
    ft_taken: float = 0.0


@dataclass
class Team:
    games: int = 0
    minutes: float = 0.0
    production: float = 0.0
    players: dict[str, Player] = field(default_factory=lambda: defaultdict(Player))

    def copy(self) -> "Team":
        """A snapshot that later games won't change."""
        players = defaultdict(Player)
        players.update({n: replace(p)
                        for n, p in self.players.items()})
        return Team(self.games, self.minutes, self.production, players)

    def to_list(self) -> list:
        return [self.games, round(self.minutes, 1), round(self.production, 1),
                {n: [p.games, round(p.minutes, 1), round(p.production, 1),
                     p.ft_made, p.ft_taken]
                 for n, p in self.players.items()}]

    @classmethod
    def from_list(cls, data: list) -> "Team":
        players = defaultdict(Player)
        players.update({n: Player(*p) for n, p in data[3].items()})
        return cls(*data[:3], players)

    def add(self, box: list) -> None:
        """box: [name, starter, minutes, production, ft made, ft taken] rows
        for one game."""
        for name, _, _, _, made, taken in box:
            if taken:
                self.players[key(name)].ft_made += made
                self.players[key(name)].ft_taken += taken
        played = [r for r in box if r[2] > 0]
        if sum(r[2] for r in played) < 150:
            return  # incomplete box score
        self.games += 1
        for name, _, minutes, production, _, _ in played:
            p = self.players[key(name)]
            p.games += 1
            p.minutes += minutes
            p.production += production
            self.minutes += minutes
            self.production += production

    def next_season(self) -> "Team":
        """Nothing carries over except free throw records."""
        players = defaultdict(Player)
        players.update({n: Player(ft_made=p.ft_made, ft_taken=p.ft_taken)
                        for n, p in self.players.items() if p.ft_taken})
        return Team(players=players)

    def ft_percentage(self, name: str) -> float:
        p = self.players.get(key(name)) or Player()
        return ((p.ft_made + PRIOR_SHOTS * AVERAGE_FT)
                / (p.ft_taken + PRIOR_SHOTS))

    def share(self, name: str) -> float:
        """Usual fraction of a game this player is on the floor."""
        if not self.games:
            return 0.5
        p = self.players.get(name)
        return (p.minutes / 40 if p else 0.0) / self.games

    def value(self, name: str) -> float:
        """Production per 40 minutes above the team's average player."""
        if not self.minutes:
            return 0.0
        average = self.production / self.minutes
        p = self.players.get(name)
        if not p:
            return 0.0
        extra = 20 * PRIOR_GAMES
        rate = (p.production + extra * average) / (p.minutes + extra)
        return 40 * (rate - average)


def production(points, fga, fgm, fta, ftm, orb, reb, ast, stl, blk, to, pf) -> float:
    """Hollinger's Game Score."""
    return (points + 0.4 * fgm - 0.7 * fga - 0.4 * (fta - ftm) + 0.7 * orb
            + 0.3 * (reb - orb) + stl + 0.7 * ast + 0.7 * blk - 0.4 * pf - to)


def box_rows(rows: list) -> list:
    """ncaa.fetch_box() rows in the form Team.add() takes."""
    return [[r[0], r[1], r[2], production(*r[3:]), r[7], r[6]] for r in rows]


class Floor:
    """Follows substitutions for both teams through one game."""

    def __init__(self, home_starters=(), away_starters=(), home=(), away=()):
        self.on = {1: {key(n) for n in home_starters},
                   -1: {key(n) for n in away_starters}}
        self.since = {1: {}, -1: {}}  # when each player last came in
        # Players already known for each team, to read names correctly.
        self.roster = {1: self.on[1] | set(home), -1: self.on[-1] | set(away)}

    def play(self, text: str, side: int, now: float = 0.0) -> None:
        """now: seconds played so far."""
        if not side or text[:3].lower() not in ("sub", "sta"):
            return
        before = set(self.on[side])
        self._change(text, side)
        for name in self.on[side] - before:
            self.since[side][name] = now

    def _change(self, text: str, side: int) -> None:
        on = self.on[side]
        if m := SWAP.match(text):
            on.discard(key(m[2]))
            on.add(key(m[1]))
        elif m := SUB.match(text):
            # "Subbing in for Team-Player": team names can hold hyphens too.
            options = [key(part) for part in
                       (m[2][i + 1:] for i, c in enumerate(m[2]) if c == "-")]
            if not options:
                return
            if m[1].lower() == "out":
                on.discard(next((o for o in options if o in on), options[0]))
            else:
                known = self.roster[side]
                on.add(next((o for o in options if o in known), options[0]))
        elif m := STARTER.match(text):
            on.add(key(m[1]))

    def tired(self, side: int, now: float) -> float:
        """Average minutes the players on the floor have gone without a rest.
        Halftime counts as one."""
        on = self.on[side]
        if not 4 <= len(on) <= 6:
            return float("nan")
        half = 1200 if now >= 1200 else 0
        return sum(now - max(half, self.since[side].get(n, 0)) for n in on) / len(on) / 60

    def ft(self, side: int, team: Team | None) -> float:
        """Average free throw percentage of the players on the floor."""
        on = self.on[side]
        if team is None or not 4 <= len(on) <= 6:
            return float("nan")
        return sum(team.ft_percentage(n) for n in on) / len(on)

    def summary(self, side: int, team: Team | None) -> tuple[float, float]:
        """(usual minutes on the floor, 0-5; production edge over usual).
        Substitution logs have gaps, so four to six tracked players will do."""
        on = self.on[side]
        if team is None or not team.games or not 4 <= len(on) <= 6:
            return float("nan"), float("nan")
        scale = 5 / len(on)
        return (scale * sum(team.share(n) for n in on),
                scale * sum(team.value(n) for n in on))


@dataclass
class Lineups:
    """What is known about both teams' players before tip-off."""
    home: Team | None = None
    away: Team | None = None
    home_starters: list = field(default_factory=list)
    away_starters: list = field(default_factory=list)
