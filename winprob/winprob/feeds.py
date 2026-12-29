"""Public live feeds: plays from ESPN and Kalshi, and Kalshi's order books.

None needs a login, and nothing here can place an order. Every play list comes
back in the shape features.game_states() takes:
[period, clock, home score, away score, by the home team, text]
"""
import re
from collections import defaultdict
from datetime import datetime
from math import log
from statistics import median

from .deep import kind_of
from .espn_text import SKIP, wording
from .lineups import key
from .ncaa import clock_seconds

ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/"
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
KALSHI_READ = "https://external-api-read.kalshi.com/trade-api/v2"  # no cache; limits are per account
SERIES = {"mens-college-basketball": ("KXNCAAMBGAME", "NCAAMB"),
          "womens-college-basketball": ("KXNCAAWBGAME", "NCAAWB"),
          "nba": ("KXNBAGAME", "NBA")}
MEN = "mens-college-basketball"


def seconds(stamp: str | None) -> float | None:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp() if stamp else None


# ESPN

CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/"


def betting_line(odds: list, closing: bool = False) -> float | None:
    """Points the home team is favored by: the median of the sportsbooks. Lines
    set during the game are left out, because they already know the score. With
    `closing`, only lines marked as closing count, for a game under way."""
    found = []
    for o in odds or []:
        if not o or "live" in ((o.get("provider") or {}).get("name") or "").lower():
            continue
        line = o.get("spread")
        if closing or line is None:
            close = (o.get("homeTeamOdds") or {}).get("close") or {}
            line = (close.get("pointSpread") or {}).get("american")
        try:
            found.append(0.0 if str(line).upper() in ("EVEN", "PK") else -float(line))
        except (TypeError, ValueError):
            pass
    return median(found) if found else None


def espn_games(data: dict) -> list[dict]:
    games = []
    for e in data.get("events", []):
        c = e["competitions"][0]
        teams = {t["homeAway"]: t for t in c["competitors"]}
        address = (c.get("venue") or {}).get("address") or {}
        city, state = address.get("city"), address.get("state")
        game = {"id": e["id"], "start": seconds(e["date"]),
                "state": e["status"]["type"]["state"],
                "neutral": bool(c.get("neutralSite")),
                "line": None if e["status"]["type"]["state"] != "pre"
                else betting_line(c.get("odds")),
                "city": f"{city}, {state}" if city and state else ""}
        for side, t in teams.items():
            names = t["team"]
            game[side] = {"id": names["id"], "score": int(t.get("score") or 0),
                          "names": [names.get(k) or "" for k in (
                              "location", "shortDisplayName", "displayName")]}
        if len(teams) == 2:
            games.append(game)
    return games


def espn_plays(data: dict, home_id: str) -> tuple[list, list]:
    """(plays, when each was stamped)"""
    rows, stamps = [], []
    for p in data.get("plays", []):
        kind, text = p["type"].get("text", ""), p.get("text") or ""
        if not text or kind in SKIP:
            continue
        team = (p.get("team") or {}).get("id")
        rows.append([p["period"]["number"], p["clock"]["displayValue"],
                     p.get("homeScore"), p.get("awayScore"),
                     None if team is None else team == home_id, wording(kind, text)])
        stamps.append(seconds(p.get("wallclock")))
    return rows, stamps


def espn_starters(data: dict, home_id: str) -> dict[str, list]:
    out = {"home": [], "away": []}
    for side in (data.get("boxscore") or {}).get("players", []):
        for a in (side.get("statistics") or [{}])[0].get("athletes", []):
            if a.get("starter"):
                out["home" if side["team"]["id"] == home_id else "away"].append(
                    a["athlete"]["displayName"])
    return out


# Kalshi

FOUL = re.compile(r"^(.*?)foul on (.+?)\.?$", re.I)
STOLEN = re.compile(r"turnover(, stolen by .+)?\.$", re.I)


def kalshi_text(kind: str, text: str) -> str:
    if m := FOUL.match(text):
        return f"{m[1] or 'Personal '}foul committed by {m[2]}."
    if "timeout" in kind:
        return f"{text} (timeout)"
    # It names the kind of turnover unless it was a steal.
    return STOLEN.sub("turnover (steals).", text)


def kalshi_plays(data: dict, home_id: str) -> tuple[list, list]:
    events = [(e.get("sequence", 0), p.get("period_number", 1), e)
              for p in (data.get("pbp") or {}).get("periods", []) for e in p["events"]]
    rows, stamps = [], []
    for _, period, e in sorted(events, key=lambda x: x[:2]):
        kind, team = e.get("event_type", ""), e.get("attribution")
        if kind in ("startperiod", "endperiod", "officialtimeout") or not e.get("clock"):
            continue
        text = kalshi_text(kind, e.get("description") or "")
        if team and text.startswith("Tip-off"):
            text = "Jump Ball won by the tip"  # the team it names won it
        rows.append([period, e["clock"], e.get("home_points"), e.get("away_points"),
                     team == home_id if team else None, text])
        stamps.append(e.get("wall_clock"))
    return rows, stamps


def flipped(details: dict, tickers: dict, markets: list[dict]) -> bool:
    """Does Kalshi list the teams the other way round from ESPN? It happens at
    neutral sites. tickers: from pair(), so "home" is ESPN's home team."""
    team = {m["ticker"]: (m.get("custom_strike") or {}).get("basketball_team") for m in markets}
    home = details.get("home_team_id")
    return home is not None and home == team.get(tickers["away"])


def flip(rows: list) -> list:
    """The same plays with home and away exchanged."""
    return [[p, c, a, h, None if side is None else not side, text]
            for p, c, h, a, side, text in rows]


def flip_live(live: dict) -> dict:
    other = {"home": "away", "away": "home"}
    return live | {"home_points": live.get("away_points"), "away_points": live.get("home_points"),
                   "possession": other.get(live.get("possession"), live.get("possession"))}


def play_number(play_id) -> int:
    digits = re.search(r"\d+$", str(play_id or ""))
    return int(digits[0]) if digits else -1


def kalshi_newest(data: dict) -> int:
    """The number of the newest play in Kalshi's play-by-play."""
    return max((play_number(e.get("play_id")) for p in
                (data.get("pbp") or {}).get("periods", []) for e in p["events"]), default=-1)


def kalshi_live(live: dict, score: tuple) -> tuple[int, list | None]:
    """(play number, play) from Kalshi's live score, which shows a play a little
    before the play-by-play does. score: (home, away) before it.

    It says who has the ball after the play, not who made it. A miss or rebound
    belongs to the team with the ball, a turnover or foul to the other one."""
    number = play_number(live.get("txodds_last_play_id"))
    text, ball = live.get("last_play") or "", live.get("possession")
    home, away, clock = (live.get(k) for k in ("home_points", "away_points",
                                               "period_remaining_time"))
    if not clock or home is None or away is None or not live.get("period"):
        return number, None
    low, side = text.lower(), None
    if home != score[0] or away != score[1]:
        side = home > score[0] if (home > score[0]) != (away > score[1]) else None
    elif ball in ("home", "away"):
        if "offensive foul" in low or "timeout" in low:
            return number, None
        if "miss" in low or "rebound" in low:
            side = ball == "home"
        elif "turnover" in low or "foul" in low:
            side = ball != "home"
    if side is None and (home, away) == tuple(score):
        return number, None  # nothing we can use yet
    return number, [live["period"], clock, home, away, side, kalshi_text("", text)]


SHORT = re.compile(r"\b([A-Z])\.([A-Z][\w'’.-]+(?: (?:Jr|Sr|II|III|IV|V)\b\.?)?)")


def spot(row: list) -> tuple[int, float]:
    """How far into the game a play is."""
    return row[0], -(clock_seconds(row[1]) or 0.0)


def merged(espn: list, kalshi: list, players=()) -> list:
    """ESPN's plays, then any that Kalshi has shown and ESPN has not. ESPN has
    substitutions and full names, so it is the base. The clocks can differ by a
    second. Kalshi's "J.Smith" becomes the one player in `players` it fits."""
    end = max(map(spot, espn), default=(0, 0.0))
    points = max(((r[2] or 0) + (r[3] or 0) for r in espn), default=0)
    extra = [r for r in kalshi if spot(r) > (end[0], end[1] + 1)
             or spot(r) >= (end[0], end[1] - 1) and (r[2] or 0) + (r[3] or 0) > points]

    def full(m):
        fits = [n for n in players if n.startswith(m[1].lower()) and n.endswith(key(m[2]))]
        return fits[0] if len(fits) == 1 else m[0]
    return espn + [r[:5] + [SHORT.sub(full, r[5])] for r in extra]


SAME = {"madeR": "made2", "missR": "miss2", "oreb": "dreb", "sfoul": "foul",
        "ofoul": "foul"}


def filled(kalshi: list, espn: list) -> list:
    """Kalshi's plays with what only ESPN tells: substitutions and timeouts, put in
    where the clock says, and full wording (a layup, who stole the ball) for the
    plays both have. Kalshi's order, clock and score stay as they are."""
    def look(r):
        kind = kind_of(r[5].lower(), False)
        return r[0], r[4], SAME.get(kind, kind)
    known, extra, after = defaultdict(list), [], defaultdict(list)
    for r in espn:
        low = r[5].lower()
        if low[:3] == "sub" or "timeout" in low and r[4] is not None:
            extra.append(r)
        elif (what := look(r))[2] in ("stl", "blk"):
            after[what[0], what[2]].append(r)
        elif what[2]:
            known[what].append(r)
    away = lambda a, b: abs((clock_seconds(a[1]) or 0) - (clock_seconds(b[1]) or 0))
    out, i = [], 0
    for r in kalshi:
        while i < len(extra) and spot(extra[i]) < spot(r):
            out.append(extra[i])
            i += 1
        what = look(r)
        same = [e for e in known[what] if away(e, r) <= 4
                and (what[2] not in ("made2", "made3", "ftm") or e[2:4] == r[2:4])]
        if not same:
            out.append(r)
            continue
        e = min(same, key=lambda e: away(e, r))
        known[what].remove(e)
        # ESPN calls every foul personal; only Kalshi says it was a shooting foul.
        out.append(r if what[2] == "foul" else r[:5] + [e[5]])
        other = {"tov": "stl", "miss2": "blk", "miss3": "blk"}.get(what[2])
        for b in after[what[0], other]:
            if e[1] == b[1] and b[4] is not None and b[4] != r[4]:
                out.append(r[:4] + b[4:6])
                after[what[0], other].remove(b)
                break
    return out


def plain(name: str) -> str:
    name = re.sub(r"^st\.? ", "saint ", name.lower())
    name = re.sub(r"\bst\b\.?(?=$|\s|')", "state", name)
    return re.sub(r"[^a-z0-9]", "", name)


def rated_names(names: list, scoreboard: list) -> list:
    """The ratings' names for a game's two teams. ESPN's id may be new to us, as
    for a Division III team's first game here: then take the name from the game
    its opponent is listed in on NCAA.com's scoreboard today."""
    if len([n for n in names if n]) != 1:
        return names
    known = names[0] or names[1]
    listed = [g for g in scoreboard if known in (g.home, g.away)]
    if len(listed) != 1:
        return names
    other = listed[0].away if listed[0].home == known else listed[0].home
    return [n or other for n in names]


def pair(game: dict, markets: list[dict]) -> dict | None:
    """{"home": ticker, "away": ticker} for an ESPN game, from open Kalshi
    markets. One team's name has to match and the other must not match a
    different game; the start has to be on the same day."""
    names = {side: {plain(n) for n in game[side]["names"]} for side in ("home", "away")}
    events: dict[str, list] = {}
    for m in markets:
        events.setdefault(m["event_ticker"], []).append(m)
    found = []
    for two in events.values():
        if len(two) != 2:
            continue
        start = seconds(two[0].get("occurrence_datetime")
                        or two[0].get("expected_expiration_time"))
        if start is None or abs(start - game["start"]) > 6 * 3600:
            continue
        label = [plain(m.get("yes_sub_title") or m.get("no_sub_title") or "") for m in two]
        for a, b in ((0, 1), (1, 0)):
            hits = (label[a] in names["home"]) + (label[b] in names["away"])
            if hits:
                found.append((hits, two[a]["ticker"], two[b]["ticker"]))
    found.sort(reverse=True)
    if not found or (len(found) > 1 and found[0][0] == found[1][0]):
        return None  # unknown or ambiguous: don't trade it
    return {"home": found[0][1], "away": found[0][2]}


LOG_ODDS_PER_POINT = 0.154  # how Kalshi prices compared with closing point spreads


def market_line(buy_home: float, buy_away: float) -> float | None:
    """Points the home team is favored by, from the prices to buy each side on
    Kalshi before tip-off. None if the prices are too far apart or too close to
    certain to say anything useful."""
    middle = (buy_home + 1 - buy_away) / 2
    if not -1e-9 <= buy_home + buy_away - 1 <= 0.0601 or not 0.02 < middle < 0.98:
        return None
    return round(log(middle / (1 - middle)) / LOG_ODDS_PER_POINT, 1)


def open_markets(client, league: str) -> list[dict]:
    markets, cursor = [], ""
    for _ in range(10):
        r = client.get(KALSHI + "/markets", params={
            "series_ticker": SERIES[league][0], "status": "open", "limit": 1000,
            **({"cursor": cursor} if cursor else {})})
        r.raise_for_status()
        markets += r.json()["markets"]
        cursor = r.json().get("cursor")
        if not cursor:
            break
    return markets


def listed_line(game: dict, markets: list[dict]) -> float | None:
    """market_line() from the prices in the list of open markets."""
    tickers = pair(game, markets)
    if not tickers:
        return None
    buy = {m["ticker"]: float(m.get("yes_ask_dollars") or 0) for m in markets}
    if not all(buy[t] for t in tickers.values()):
        return None
    return market_line(buy[tickers["home"]], buy[tickers["away"]])


def trade(row: dict) -> tuple[str, list]:
    """(ticker, [Yes price, contracts, side the taker bought, time])."""
    when = datetime.fromisoformat(row["created_time"].replace("Z", "+00:00")).timestamp()
    return row["ticker"], [round(float(row["yes_price_dollars"]), 4), float(row["count_fp"]),
                           row["taker_outcome_side"], round(when, 3)]


def asks(book: dict) -> list[list[float]]:
    """[[price, contracts]] to buy Yes, cheapest first. A bid for No at 40c is
    an offer to sell Yes at 60c."""
    levels = (book.get("orderbook_fp") or {}).get("no_dollars") or []
    return sorted([round(1 - float(p), 4), float(n)] for p, n in levels)


def bids(book: dict) -> list[list[float]]:
    """[[price, contracts]] waiting to buy Yes, best first: the queue our own
    order would join."""
    levels = (book.get("orderbook_fp") or {}).get("yes_dollars") or []
    return sorted(([round(float(p), 4), float(n)] for p, n in levels), reverse=True)
