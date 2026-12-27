"""One wording and one meaning of "side" for every play-by-play format.

NCAA.com has used three wordings since 2023, and tags plays inconsistently:
fouls go under the team that was fouled, and a steal repeats the turnover under
the other team. After standardize(), side is always the team that acted.
"""
import re
from collections import Counter, defaultdict

SUBBED = re.compile(r"^Subbing (?:in|out) for (.+?)-")
# "Defensive rebound by UCLA's Jaime Jaquez Jr.", "Jumper MISSED by Doe, John"
GAINS = re.compile(r"\((.+?) gains poss")
BY = re.compile(r"^(?P<what>[\w ]*?)(?<!committed)\s+(?:by|on) (?P<who>.+?)"
                r"(?: \(.+? draws the foul\))?(?: \[(?P<note>.+?)\])?\s*$")


def reword(what: str, player: str, note: str) -> str | None:
    w = what.lower()
    if "foul" in w:
        return f"{what} committed by {player}."
    if "rebound" in w or "turnover" in w:
        return f"{player} {w}" + (f" ({note})" if note else "")
    if w == "steal":
        return f"{player} steals"
    if any(s in w for s in ("jumper", "layup", "pointer", "dunk", "free throw")):
        verb = "misses" if "missed" in w else "makes"
        shot = re.sub(r"\s*(missed|good)\s*", "", w).replace("3 pointer", "3-point shot")
        return f"{player} {verb} {shot}"
    return None


def standardize(plays: list) -> list[tuple]:
    """[(period, clock, home, away, side, text)], side 1 home, -1 away, 0 unknown."""
    votes = defaultdict(Counter)
    for *_, by_home, text in plays:
        if m := SUBBED.match(text):
            votes[m[1]][by_home] += 1
    owner = {team: v.most_common(1)[0][0] for team, v in votes.items()}

    def named(team, default):
        if team in owner or not team:  # "Iowa" must not match "Iowa St."
            return owner.get(team, default)
        close = [n for n in owner if n.startswith(team) or team.startswith(n)]
        return owner[max(close, key=len)] if close else default

    out = []
    for period, clock, home, away, by_home, text in plays:
        if "draws the foul" in text and " on " not in text.split("(")[0]:
            by_home = None if by_home is None else not by_home
        elif "turnover" in text and " steals)" in text:
            by_home = None if by_home is None else not by_home
        elif m := BY.match(text):
            team, _, player = m["who"].rpartition("'s ")
            by_home = named(team.strip(), by_home)
            if not team and ", " in m["who"]:  # "Doe, John"
                last, first = m["who"].split(", ", 1)
                player = f"{first} {last}"
            text = reword(m["what"], player.strip(), m["note"]) or text
        elif m := GAINS.search(text):
            by_home = named(m[1], by_home)
        out.append((period, clock, home, away,
                    {True: 1, False: -1}.get(by_home, 0), text))
    return out
