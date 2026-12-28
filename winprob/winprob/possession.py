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
FOUL = re.compile(r"\bfouls?\b")  # the word, not a name such as Foulland
LATE_SHOOTING = 15  # seconds a shooting foul on a basket may be listed after it
IGNORED = ("subbing", "substitution", "timeout", "time out", "lineup change",
           "starting lineup", "assist by")


class TeamFouls:
    """Fouls by each side this half. Feeds miss some; a 1-and-1 shows there were
    at least seven."""
    def __init__(self):
        self.count = {1: 0, -1: 0}

    def play(self, side: int, text: str) -> None:
        if not side:
            return
        if "1-and-1" in text:
            self.count[-side] = max(self.count[-side], ONE_AND_ONE)
        elif FOUL.search(text) and "turnover" not in text and "free throw" not in text:
            self.count[side] += 1


class Ball:
    def __init__(self):
        self.side = 0  # who has the ball or is shooting free throws
        self.shots = 0  # free throws still to come
        self.one_and_one = False  # the second shot needs the first to go in
        self.shooter = ""
        self.resume = None  # after a flagrant or technical: who gets the ball, shot clock
        self.queue = []  # more free throws after these: (side, shots, one_and_one, shooter)
        self.technical = (0, None)  # side and clock of the last technical foul
        self.trip = (0, 0, None, set())  # side, shots, clock and which were listed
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
        self.resume, self.queue = None, []

    def award(self, side, shots, one_and_one, shooter, left, resume=None) -> None:
        """Free throws for `side`, after any it or the other side already has."""
        if self.shots and self.technical[1] == left:
            self.queue.append((side, shots, one_and_one, shooter))
            return
        self.give(side, left)
        self.resume = resume
        self.shots, self.one_and_one, self.shooter = shots, one_and_one, shooter
        self.after_basket = False
        self.foul_clock = left

    def finish(self, side: int, made: bool, left: float) -> None:
        """The last free throw of a trip was shot."""
        resume, queue = self.resume, self.queue
        self.shots = 1  # so give() starts a new possession
        if queue:
            self.give(queue[0][0], left)
            self.shots, self.one_and_one, self.shooter = queue[0][1:]
            self.after_basket, self.foul_clock = False, left
            self.resume, self.queue = resume, queue[1:]
        elif resume:
            self.give(resume[0], left, resume[1])
        elif made:
            self.give(-side, left, after_basket=True)
        else:
            self.give(0, left)
            self.missed = side

    def listed_late(self, side: int, number: int, shots: int, left: float) -> bool:
        """Is this "1 of 2" listed after the "2 of 2" of the same trip?"""
        *trip, when, seen = self.trip
        if trip != [side, shots] or abs(when - left) > 2 or number in seen:
            self.trip = (side, shots, left, {number})
            return False
        late = number < max(seen)
        seen.add(number)
        return late

    def technical_foul(self, side: int, left: float) -> None:
        """Two free throws, then the ball goes back to whoever had it. One on each
        side at the same time cancel out."""
        if self.technical == (-side, left):
            kept = [q for q in self.queue if q[0] != side]
            if len(kept) < len(self.queue):
                self.queue = kept
            elif self.shots and self.side == side:
                self.finish(side, True, left)
        elif self.technical != (side, left):  # not a repeat
            self.technical = (side, left)
            if self.shots:
                self.queue.append((-side, 2, False, ""))
                self.resume = self.resume or (-self.side, FULL)
            else:
                clock = self.clock(left)
                self.award(-side, 2, False, "", left,
                           (self.side, FULL if math.isnan(clock) else max(clock, 1.0)))

    def expected(self) -> dict:
        """{side: (free throws to come, whether it is a one-and-one)}"""
        out = {self.side: (self.shots, self.one_and_one)} if self.shots else {}
        for side, shots, one_and_one, _ in self.queue:
            out[side] = (out.get(side, (0,))[0] + shots, one_and_one)
        return out

    def scored_and_fouled(self, side: int, left: float, shooting=False) -> bool:
        """Did `side` foul on the basket just made, for one free throw? Feeds may
        call it a personal foul, or put it a few seconds from the basket. A team
        that has the ball can't commit a shooting foul, so allow more time for those."""
        scorer, when = self.scored
        return (scorer == -side and self.side == side and self.after_basket
                and -2 <= when - left <= (LATE_SHOOTING if shooting else 8))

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
                    self.finish(self.side, True, left)
            elif left < self.foul_clock and side and not any(w in t for w in IGNORED):
                # Play went on; the rest is unknown.
                holder = self.resume[0] if self.resume else 0
                self.give(holder, left)
        if not side or any(w in t for w in IGNORED):
            return

        if "free throw" in t:
            shot = COUNTED.search(t)
            if shot and "1-and-1" not in t and self.listed_late(
                    side, int(shot[1]), int(shot[2]), left):
                return
            if side != self.side:
                mine = [q for q in self.queue if q[0] == side]
                if mine:  # the other trip comes first
                    self.queue.remove(mine[0])
                    self.queue.append((self.side, self.shots, self.one_and_one, self.shooter))
                    self.side, self.shots, self.one_and_one, self.shooter = mine[0]
            if "technical" in t and not (self.shots and side == self.side):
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
            if to_come and side == self.side and self.shots:
                self.shots, self.one_and_one = to_come, False
                self.shooter = who[1] if who else ""
            elif to_come:
                self.award(side, to_come, False, who[1] if who else "", left)
            else:
                if side != self.side:
                    self.resume, self.queue = None, []
                self.finish(side, made, left)
        elif "turnover" in t or "offensive foul" in t:
            if self.shots and self.resume and self.technical[1] == left:
                self.resume = (-side, FULL)  # the technical's free throws come first
            else:
                self.give(-side, left)
        elif FOUL.search(t):
            if "technical" in t:
                self.technical_foul(side, left)
                return
            self.fouled = (-side, left)
            drawn = DRAWS.search(text)
            shooter = drawn[1] if drawn else ""
            shots, one_and_one = 0, False
            if self.scored_and_fouled(side, left, "shooting" in t):
                shots = 1
            elif "shooting" in t:
                shots = 2
            elif "flagrant" in t or fouls >= TWO_SHOTS:
                shots = 2
            elif fouls >= ONE_AND_ONE:
                shots, one_and_one = 2, True
            if shots:
                self.award(-side, shots, one_and_one, shooter, left,
                           (-side, FULL) if "flagrant" in t else None)
            elif self.shots and self.technical[1] == left:
                pass  # a technical's free throws are still to come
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
