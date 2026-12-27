"""Who has the ball, how they got it, the shot clock, and free throws to come.

None of this is in the feeds directly, so it is worked out from play text, the
score and team fouls, using plays from playtext.standardize(). On NCAA.com most
made free throws have no play of their own, the score just goes up, and since
2025-26 every rebound is called defensive.
"""
import math
import re

FULL, SHORT = 30.0, 20.0  # shot clock, and after an offensive rebound or foul
ONE_AND_ONE, TWO_SHOTS = 7, 10  # team fouls in a half that bring free throws

COUNTED = re.compile(r"(\d)(?:st|nd|rd)? of (\d)")
SHOOTER = re.compile(r"^(.+?) ?(?:makes|misses)\b")
DRAWS = re.compile(r"\((.+?) draws the foul\)")
IGNORED = ("subbing", "substitution", "timeout", "time out", "lineup change",
           "starting lineup", "assist by")


def awarded(plays: list, i: int) -> tuple[int, bool, str]:
    """(shots, one-and-one, shooter) where the text doesn't say what kind of foul
    it was, which is known live. Read it from the first free throw that follows;
    -1 shots if that isn't numbered. Nothing here reveals whether a shot went in."""
    for period, clock, _, _, _, text in plays[i + 1:i + 15]:
        if (period, clock) != plays[i][:2]:
            break
        t = text.lower()
        if "free throw" in t and "technical" not in t:
            shot, who = COUNTED.search(t), SHOOTER.match(text)
            name = who[1] if who else ""
            if "1-and-1" in t:
                return 2, True, name
            return (int(shot[2]) if shot else -1), False, name
        if "foul" in t:
            break
    return 0, False, ""


class Ball:
    def __init__(self):
        self.side = 0  # who has the ball or is shooting free throws
        self.shots = 0  # free throws still to come
        self.one_and_one = False  # the second shot needs the first to go in
        self.shooter = ""
        self.after_basket = False
        self.missed = 0  # side that took the last missed shot
        self.scored = (0, None)  # side and clock of the last basket
        self.since, self.limit, self.foul_clock = 0.0, FULL, None

    def give(self, side: int, left: float, limit=FULL, after_basket=False) -> None:
        # Plays are often listed twice: don't restart the clock for a repeat.
        if side != self.side or self.shots:
            self.since, self.limit = left, limit
            self.after_basket = after_basket
        self.side, self.shots, self.one_and_one = side, 0, False

    def award(self, side, shots, one_and_one, shooter, left) -> None:
        self.give(side, left)
        self.shots, self.one_and_one, self.shooter = shots, one_and_one, shooter
        self.after_basket = False
        self.foul_clock = left

    def play(self, left: float, side: int, text: str, gained: dict,
             fouls: int, hint: tuple | None = None) -> None:
        """left: clock in the period. side: the team that acted. gained: points
        each side just got. fouls: side's team fouls this half, with this one."""
        t = text.lower()
        if self.shots and "free throw" not in t:
            made = min(self.shots, gained.get(self.side, 0))
            if made and "makes" not in t:
                self.shots -= made
                self.one_and_one = False
                if not self.shots:
                    self.shots = 1  # so give() starts a new possession
                    self.give(-self.side, left, after_basket=True)
            elif left < self.foul_clock:
                self.shots = self.side = 0  # play went on; the rest is unknown
        if not side or any(w in t for w in IGNORED):
            return

        if "free throw" in t:
            shot = COUNTED.search(t)
            if "technical" in t:
                return
            made, who = "makes" in t, SHOOTER.match(text)
            if shot:
                to_come = int(shot[2]) - int(shot[1])
            else:
                to_come = max(0, self.shots - 1) if side == self.side else 0
            if "1-and-1" in t:
                to_come = 1 if "1st" in t and made else 0
            elif self.one_and_one and not made:
                to_come = 0
            self.shots = max(self.shots, 1)
            if to_come:
                self.award(side, to_come, False, who[1] if who else "", left)
            elif made:
                self.give(-side, left, after_basket=True)
            else:
                self.give(0, left)
                self.missed = side
        elif "turnover" in t or "offensive foul" in t:
            self.give(-side, left)
        elif "foul" in t:
            if "technical" in t:
                return
            drawn = DRAWS.search(text)
            shooter = drawn[1] if drawn else ""
            shots, one_and_one = 0, False
            if hint is not None and hint[0] >= 0:
                shots, one_and_one, shooter = hint
            elif hint is not None:
                shooter = hint[2]
                shots = 1 if self.scored == (-side, left) else 2
                one_and_one = shots == 2 and ONE_AND_ONE <= fouls < TWO_SHOTS
            elif "shooting" in t:
                shots = 1 if self.scored == (-side, left) else 2
            elif "flagrant" in t or fouls >= TWO_SHOTS:
                shots = 2
            elif fouls >= ONE_AND_ONE:
                shots, one_and_one = 2, True
            if shots:
                self.award(-side, shots, one_and_one, shooter, left)
            elif self.side == -side:
                if self.clock(left) < SHORT:
                    self.since, self.limit = left, SHORT
                self.after_basket = False
            else:
                self.give(-side, left)
        elif "steals the ball from" in t:
            self.give(-side, left)  # listed under the team that lost it
        elif "makes" in t or "dunks" in t:
            self.scored = (side, left)
            self.give(-side, left, after_basket=True)
        elif "miss" in t:
            self.missed = side
            self.give(0, left)
        elif "rebound" in t and not self.shots:
            self.give(side, left, SHORT if side == self.missed else FULL)
        elif "gains" in t or "steal" in t:
            self.give(side, left)

    def clock(self, left: float) -> float:
        """Estimated shot clock; it never shows more than the period clock."""
        if not self.side or self.shots:
            return math.nan
        return min(left, max(0.0, self.limit - (self.since - left)))

    def points_coming(self, percentage: float) -> float:
        """Points the pending free throws are worth on average."""
        if self.one_and_one:
            return percentage + percentage ** 2
        return self.shots * percentage
