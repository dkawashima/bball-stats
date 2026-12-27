"""Team ratings in points, built from final scores only, updated game by game."""
from .ratings import HOME_EDGE

MAX_SURPRISE = 25.0  # stop blowouts from swinging ratings


class Strength:
    def __init__(self, ratings: dict[str, float] | None = None,
                 k: float = 0.1, carry: float = 0.75):
        self.ratings = dict(ratings or {})
        self.k = k  # how far one result moves a rating
        self.carry = carry  # share of a rating kept into the next season

    def expected(self, home: str, away: str) -> float:
        return (self.ratings.get(home, 0.0) - self.ratings.get(away, 0.0)
                + HOME_EDGE)

    def update(self, home: str, away: str, margin: float) -> None:
        surprise = margin - self.expected(home, away)
        step = self.k * max(-MAX_SURPRISE, min(MAX_SURPRISE, surprise))
        self.ratings[home] = self.ratings.get(home, 0.0) + step
        self.ratings[away] = self.ratings.get(away, 0.0) - step

    def new_season(self) -> None:
        self.ratings = {t: r * self.carry for t, r in self.ratings.items()}
