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


class Ball:
    def __init__(self):
        self.side = 0  # who has the ball or is shooting free throws
        self.shots = 0  # free throws still to come
        self.one_and_one = False  # the second shot needs the first to go in
        self.shooter = ""
        self.keeps_ball = False  # after a flagrant foul: free throws, then the ball
        self.after_basket = False
        self.missed = 0  # side that took the last missed shot
        self.scored = (0, None)  # side and clock of the last basket
        self.fouled = (0, None)  # side and clock of a foul not yet shot for
        self.since, self.limit, self.foul_clock = 0.0, FULL, None

    def give(self, side: int, left: float, limit=FULL, after_basket=False) -> None:
        # Plays are often listed twice: don't restart the clock for a repeat.
        if side != self.side or self.shots:
            self.since, self.limit = left, limit
            self.after_basket = after_basket
        self.side, self.shots, self.one_and_one = side, 0, False
        self.keeps_ball = False

    def award(self, side, shots, one_and_one, shooter, left, keeps_ball=False) -> None:
        self.give(side, left)
        self.keeps_ball = keeps_ball
        self.shots, self.one_and_one, self.shooter = shots, one_and_one, shooter
        self.after_basket = False
        self.foul_clock = left

    def after_last(self, side: int, left: float) -> None:
        """The last free throw went in."""
        if self.keeps_ball:
            self.give(side, left)
        else:
            self.give(-side, left, after_basket=True)

    def scored_and_fouled(self, side: int, left: float) -> bool:
        """Did `side` foul on the basket just made, for one free throw? Feeds may
        call it a personal foul, or put it a few seconds from the basket."""
        scorer, when = self.scored
        return (scorer == -side and self.side == side and self.after_basket
                and -2 <= when - left <= 8)

    def play(self, left: float, side: int, text: str, gained: dict,
             fouls: int) -> None:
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
                    self.after_last(self.side, left)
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
            elif side == self.side and self.shots:
                to_come = self.shots - 1
            else:
                # Shots for a foul we took for an ordinary one: two, unless the
                # basket counted.
                to_come = int(self.fouled == (side, left) != self.scored)
            self.fouled = (0, None)
            if "1-and-1" in t:
                to_come = 1 if "1st" in t and made else 0
            elif self.one_and_one and not made:
                to_come = 0
            self.shots = max(self.shots, 1)
            if to_come:
                self.award(side, to_come, False, who[1] if who else "", left,
                           self.keeps_ball)
            elif made or self.keeps_ball:
                self.after_last(side, left)
            else:
                self.give(0, left)
                self.missed = side
        elif "turnover" in t or "offensive foul" in t:
            self.give(-side, left)
        elif "foul" in t:
            if "technical" in t:
                return
            self.fouled = (-side, left)
            drawn = DRAWS.search(text)
            shooter = drawn[1] if drawn else ""
            shots, one_and_one = 0, False
            if self.scored_and_fouled(side, left):
                shots = 1
            elif "shooting" in t:
                shots = 2
            elif "flagrant" in t or fouls >= TWO_SHOTS:
                shots = 2
            elif fouls >= ONE_AND_ONE:
                shots, one_and_one = 2, True
            if shots:
                self.award(-side, shots, one_and_one, shooter, left, "flagrant" in t)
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
        elif "gains" in t or "steal" in t or "ball won by" in t:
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
