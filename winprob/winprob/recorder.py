"""Records live plays and Kalshi prices. If trader.py is here too (it is kept out
of this public repository), it also makes paper trades as it goes.

    python -m winprob.recorder            # until stopped; one file per day
    python -m winprob.recorder --league nba --hours 3   # record only

With RECORDINGS_BUCKET set, it copies the files to that S3 bucket every 10 minutes
and when stopped. With a Kalshi key (see stream.py) it hears about prices and trades
as they happen, instead of asking every second or two. It never places an order: it
has no code to send one.
"""
import argparse
import asyncio
import gzip
import json
import logging
import os
import shutil
import signal
import time
from datetime import datetime
from pathlib import Path

import httpx

from . import fastcast, feeds, ncaa, stream
from .model import Bundle

try:
    from .trader import Trader
except ImportError:
    Trader = None

log = logging.getLogger("recorder")
EARLY = 15 * 60  # start watching a game this long before tip-off


class Recorder:
    def __init__(self, client: httpx.AsyncClient, out: Path, league: str = feeds.MEN,
                 trader=None):
        self.client, self.out, self.league, self.trader = client, out, league, trader
        self.series, self.kalshi_league = feeds.SERIES[league]
        self.games: dict[str, dict] = {}
        self.tasks: dict[str, asyncio.Task] = {}
        self.queues: dict[str, list] = {}  # bids by market
        self.seen: dict[tuple, list] = {}  # plays by (game, source)
        self.books: dict[str, tuple] = {}
        self.markets: list[dict] = []
        self.milestones: dict[str, dict] = {}  # by Kalshi event
        self.ncaa: list = []
        self.asked_live = 0.0
        self.desk = None  # places real orders; off unless --trade asks for it
        self.errors: dict[str, int] = {}
        self.push: asyncio.Queue | None = None  # topics to follow on ESPN's push feed
        self.pushed: dict[str, asyncio.Event] = {}  # by topic
        self.bucket = os.getenv("RECORDINGS_BUCKET")
        self.run_name = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        self.uploaded: dict[Path, int] = {}
        self.traded: tuple[float, set] = 0.0, set()  # newest trade's time, ids we've seen
        try:
            self.key = stream.login()
        except Exception as e:  # say what, but never show the key
            log.error("can't read the Kalshi key (%s); asking for prices instead",
                      type(e).__name__)
            self.key = None
        self.heard: dict[str, list] = {}  # books from Kalshi's stream, by ticker
        self.fresh: dict[str, list] = {}  # its trades not yet recorded, by ticker
        self.streamed: set[str] = set()  # tickers whose trades it is sending
        self.pause = 0.0  # Kalshi asked us to slow down until then

    # writing

    def emit(self, kind: str, **data) -> None:
        event = {"t": round(time.time(), 3), "kind": kind, **data}
        day = datetime.now(ncaa.ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
        self.write(self.out / f"{self.league}-{day}.jsonl",
                   json.dumps(event, separators=(",", ":")))
        if self.trader:
            try:
                orders = self.trader.handle(event)
            except Exception:
                log.exception("trader failed on %s", kind)
                if self.desk:
                    self.desk.halt("the strategy failed")
                return
            for o in orders:
                log.info("%s: buy %s %s x%.0f at %.2f or less, model %.3f (%s, margin %d)",
                         o.rule, self.games[o.game][o.side]["names"][0], o.side,
                         o.contracts, o.limit, o.model, o.clock, o.margin)
            if self.desk:
                self.desk.look(data.get("game") if kind != "game" else None)

    def write(self, path: Path, line: str) -> None:
        """A full disk costs us the recording, not the trading."""
        try:
            whole = path.stat().st_size if path.exists() else 0
            try:
                with path.open("a") as f:
                    f.write(line + "\n")
            except OSError:
                os.truncate(path, whole)  # no half-written lines
                raise
        except OSError as e:
            if not self.errors.get("disk"):
                log.error("can't record: %r", e)
            self.errors["disk"] = self.errors.get("disk", 0) + 1

    def tip_off(self, g: dict) -> None:
        """Kalshi's last price before the first play is the best pregame view we
        have; the betting line stays where there is no usable price."""
        if g.get("tipped"):
            return
        g["tipped"] = True
        line, when = g.get("market") or (None, 0)
        if line is not None and time.time() - when < 120:
            self.set_line(g, line)

    def plays(self, game: str, source: str, rows: list, stamps: list) -> None:
        """Write only what changed since the last look."""
        g = self.games.get(game)
        if g and any(not str(r[5]).lower().startswith("starting lineup") for r in rows):
            self.tip_off(g)
        old = self.seen.get((game, source), [])
        keep = 0
        while keep < min(len(old), len(rows)) and old[keep] == rows[keep]:
            keep += 1
        if keep == len(rows) and len(old) == len(rows):
            return
        self.seen[game, source] = rows
        self.emit("plays", game=game, source=source, keep=keep, rows=rows[keep:],
                  stamps=stamps[keep:])

    # reading

    async def get(self, url: str, params=None) -> dict | None:
        host = url.split("/")[2]
        kalshi = url.startswith(feeds.KALSHI)
        prices = url.endswith("/orderbooks")
        if kalshi and not prices and time.time() < self.pause:
            return None  # when Kalshi limits us, prices go first
        try:
            signed = None
            if kalshi and self.key:  # shows plays 0.4 seconds sooner than unsigned
                url = url.replace(feeds.KALSHI, feeds.KALSHI_READ)
                host = url.split("/")[2]
                signed = stream.headers(*self.key, time.time(), path=httpx.URL(url).path)
            r = await self.client.get(url, params=params, headers=signed)
            if r.status_code == 429 and kalshi:
                self.pause = time.time() + (1 if signed else 3)
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, ValueError) as e:
            self.errors[host] = self.errors.get(host, 0) + 1
            if self.errors[host] in (1, 10, 100, 1000):
                log.warning("%s: %d errors, latest %r", host, self.errors[host], e)
            return None

    async def every(self, seconds: float, call, *args) -> None:
        while True:
            began = time.time()
            try:
                if await call(*args) is False:
                    return
            except Exception:
                log.exception("%s failed", call.__name__)
            await asyncio.sleep(max(min(0.05, seconds), seconds - (time.time() - began)))

    async def follow(self) -> None:
        """ESPN's push feed. Without it the recorder still checks every 2 seconds."""
        def handle(topic: str, message: dict) -> None:
            if topic in self.pushed:
                self.pushed[topic].set()
                self.emit("push", topic=topic, message=message)
        wait = 5
        while True:
            self.push, began = asyncio.Queue(), time.time()
            for topic in self.pushed:
                self.push.put_nowait(topic)
            try:
                await fastcast.listen(self.push, handle)
            except Exception as e:
                log.warning("ESPN's push feed: %r; checking every 2 seconds meanwhile", e)
            wait = 5 if time.time() - began > 60 else min(wait * 2, 600)
            await asyncio.sleep(wait)

    async def load_kalshi(self) -> None:
        """Open markets, and Kalshi's ids for its live game data."""
        markets, cursor = [], ""
        for _ in range(10):
            d = await self.get(feeds.KALSHI + "/markets", {
                "series_ticker": self.series, "status": "open", "limit": 1000,
                **({"cursor": cursor} if cursor else {})})
            if d is None:
                return
            markets += d["markets"]
            cursor = d.get("cursor")
            if not cursor:
                break
        self.markets = markets
        since = datetime.fromtimestamp(time.time() - 6 * 3600, ncaa.ZoneInfo("UTC"))
        cursor = ""
        for _ in range(10):
            d = await self.get(feeds.KALSHI + "/milestones", {
                "type": "basketball_game", "limit": 500,
                "minimum_start_date": since.strftime("%Y-%m-%dT%H:%M:%SZ"),
                **({"cursor": cursor} if cursor else {})})
            for m in (d or {}).get("milestones", []):
                if m["details"].get("league") == self.kalshi_league:
                    self.milestones[m["details"].get("main_game_event_ticker")] = m
            cursor = (d or {}).get("cursor")
            if not cursor:
                break

    async def load_ncaa(self) -> None:
        with httpx.Client(timeout=10) as client:
            self.ncaa = await asyncio.to_thread(ncaa.fetch_scoreboard, client)

    async def scoreboard(self) -> None:
        d = await self.get(f"{feeds.ESPN}{self.league}/scoreboard",
                           {"groups": 50, "limit": 300} if "college" in self.league else None)
        for g in feeds.espn_games(d or {}):
            known = self.games.get(g["id"])
            if known is None:
                if g["state"] == "post" or g["start"] - time.time() > EARLY:
                    continue
                self.begin(g)
            else:
                known.update(state=g["state"], home=g["home"], away=g["away"])
                if g["state"] != "pre":
                    self.tip_off(known)
                # The last line before tip-off is the closing line, so stop there.
                if not known.get("tipped") and g["line"] not in (None, known["line"]):
                    self.set_line(known, g["line"])
                if known["tickers"] is None:
                    self.link(known)
                if g["state"] == "post" and not known.get("done"):
                    known["done"] = time.time()

    def set_line(self, g: dict, line: float) -> None:
        g["line"] = line
        self.emit("line", game=g["id"], line=line)

    async def late_line(self, g: dict) -> bool:
        """The closing line, when we only started during the game."""
        d = await self.get(f"{feeds.CORE}{self.league}/events/{g['id']}/competitions/"
                           f"{g['id']}/odds")
        line = feeds.betting_line((d or {}).get("items"), closing=True)
        if line is not None:
            self.set_line(g, line)
        return False

    def link(self, g: dict) -> None:
        g["tickers"] = feeds.pair(g, self.markets)
        if g["tickers"]:
            m = self.milestones.get(g["tickers"]["home"].rsplit("-", 1)[0])
            g["milestone"] = m and {
                "id": m["id"], "home": m["details"].get("home_team_id"),
                "flipped": feeds.flipped(m["details"], g["tickers"], self.markets)}
            self.emit("link", game=g["id"], tickers=g["tickers"], milestone=g["milestone"])

    def begin(self, g: dict) -> None:
        espn = self.trader.bundle.matchup.espn if self.trader else {}
        g |= {"names": feeds.rated_names([espn.get(g[s]["id"]) for s in ("home", "away")],
                                         self.ncaa),
              "tickers": None, "milestone": None}
        mine = set(g["names"])
        g["ncaa"] = next((n.id for n in self.ncaa if {n.home, n.away} == mine), None)
        g["ncaa_swapped"] = any(n.id == g["ncaa"] and n.home != g["names"][0]
                                for n in self.ncaa)
        g["tipped"] = g["state"] != "pre"  # too late to see the price at tip-off
        self.games[g["id"]] = g
        g["topic"] = fastcast.topic(self.league, g["id"])
        self.pushed[g["topic"]] = asyncio.Event()
        if self.push:
            self.push.put_nowait(g["topic"])
        self.emit("game", game=g)
        self.link(g)
        log.info("watching %s at %s, Kalshi %s", g["away"]["names"][0],
                 g["home"]["names"][0], g["tickers"])
        if g["line"] is None and g["state"] != "pre":
            self.tasks[g["id"] + "line"] = asyncio.create_task(self.every(9, self.late_line, g))
        for name, seconds, call in (("espn", 0, self.espn), ("kalshi", 1.5, self.kalshi),
                                    ("ncaa", 3, self.ncaa_plays)):
            self.tasks[g["id"] + name] = asyncio.create_task(self.every(seconds, call, g))

    async def espn(self, g: dict) -> bool:
        try:  # until ESPN pushes a change, or two seconds
            await asyncio.wait_for(self.pushed[g["topic"]].wait(), 2)
        except asyncio.TimeoutError:
            pass
        self.pushed[g["topic"]].clear()
        d = await self.get(f"{feeds.ESPN}{self.league}/summary", {"event": g["id"]})
        if d is None:
            return True
        home = g["home"]["id"]
        starters = feeds.espn_starters(d, home)
        if len(starters["home"]) == len(starters["away"]) == 5 and not g.get("starters"):
            g["starters"] = True
            self.emit("start", game=g["id"], **starters)
        rows, stamps = feeds.espn_plays(d, home)
        self.plays(g["id"], "espn", rows, stamps)
        if g.get("done") and time.time() - g["done"] > 30:
            if not g.get("settled") and g["home"]["score"] != g["away"]["score"]:
                g["settled"] = True
                self.emit("final", game=g["id"], home=g["home"]["score"],
                          away=g["away"]["score"])
            for source in ("espn", "kalshi", "ncaa", "score"):
                self.seen.pop((g["id"], source), None)
            return False
        return True

    async def live(self) -> None:
        """Kalshi's live scores, one request for all games. They show a play
        before the play-by-play does, and tell us when that is worth fetching."""
        games = {g["milestone"]["id"]: g for g in self.games.values()
                 if g["milestone"] and g["state"] == "in" and not g.get("done")}
        names = sorted(games)
        # Kalshi allows 20 requests a second. With many games on, their play-by-play
        # needs more of them, so this one asks 4 times a second and not 8.
        if len(names) > 15 and time.time() - self.asked_live < 0.24:
            return
        self.asked_live = time.time()
        for i in range(0, len(names), 100):
            d = await self.get(feeds.KALSHI + "/live_data/batch",
                               [("milestone_ids", n) for n in names[i:i + 100]])
            for x in (d or {}).get("live_datas", []):
                g = games.get(x.get("milestone_id"))
                if g and x.get("details"):
                    self.live_play(g, feeds.flip_live(x["details"])
                                   if g["milestone"].get("flipped") else x["details"])

    def live_play(self, g: dict, live: dict) -> None:
        if live == g.get("live"):
            return
        before, g["live"] = g.get("live") or {}, live
        shown = [d.get(k) for d in (before, live)
                 for k in ("period_remaining_time", "txodds_last_play_id", "possession")]
        if before and shown[4] and shown[0] != shown[3] and shown[1] == shown[4]:
            # The game clock often moves a second or two before the play is named.
            self.emit("clock", game=g["id"], period=live.get("period"), clock=shown[3],
                      ball=shown[5], play=live.get("last_play"))
        rows, stamps = g.get("feed") or ([], [])
        before = [r for _, r, _ in g.setdefault("early", {}).values()] or rows
        same = g["early"].get(feeds.play_number(live.get("txodds_last_play_id")))
        score = same[0] if same else next(
            ((r[2], r[3]) for r in reversed(before) if r[2] is not None), (0, 0))
        number, row = feeds.kalshi_live(live, score)
        if row and number > g.get("newest", -1):
            g["early"][number] = score, row, live.get("last_event_created_ts")
        elif number < 0 and row:  # a game with scores but no plays
            old = self.seen.get((g["id"], "score"), [])
            score = (old[-1][2], old[-1][3]) if old else (0, 0)
            if (row[2], row[3]) != score:
                row = feeds.kalshi_live(live, score)[1]
                self.plays(g["id"], "score", old + [row],
                           [None] * len(old) + [live.get("score_last_updated_ts")])
        self.show_kalshi(g)

    def show_kalshi(self, g: dict) -> None:
        """The play-by-play, then plays that only the live score has shown."""
        rows, stamps = g.get("feed") or ([], [])
        early = [g["early"][n] for n in sorted(g.get("early", {}))]
        if rows or early:
            self.plays(g["id"], "kalshi", rows + [r for _, r, _ in early],
                       stamps + [s for *_, s in early])

    async def kalshi(self, g: dict) -> bool:
        # Ask when the live score is ahead, or now and then for corrections.
        if g["milestone"] and g["state"] == "in" and (
                g.get("early") or time.time() - g.get("asked", 0) > 6):
            g["asked"] = time.time()
            d = await self.get(f"{feeds.KALSHI}/live_data/milestone/"
                               f"{g['milestone']['id']}/game_stats")
            if d:
                rows, stamps = feeds.kalshi_plays(d, g["milestone"]["home"])
                if g["milestone"].get("flipped"):
                    rows = feeds.flip(rows)
                g["newest"] = max(g.get("newest", -1), feeds.kalshi_newest(d))
                g["early"] = {n: e for n, e in g.get("early", {}).items() if n > g["newest"]}
                g["feed"] = rows, stamps
                self.show_kalshi(g)
        return not g.get("done")

    async def ncaa_plays(self, g: dict) -> bool:
        if g["ncaa"] is None:
            return False

        def fetch():
            with httpx.Client(timeout=10) as client:
                return ncaa.fetch_pbp(client, g["ncaa"])
        if g["state"] == "in":
            try:
                rows = ncaa.parse_plays(await asyncio.to_thread(fetch))
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                self.errors["ncaa"] = self.errors.get("ncaa", 0) + 1
                return True
            rows = [list(r) for r in rows]
            if g["ncaa_swapped"]:
                rows = feeds.flip(rows)
            self.plays(g["id"], "ncaa", rows, [None] * len(rows))
        return not g.get("done")

    def tickers(self, live: bool = False) -> dict[str, tuple]:
        """{ticker: (game, side)} for the games being recorded."""
        return {t: (g["id"], side) for g in self.games.values()
                if g["tickers"] and not g.get("done") and (g["state"] == "in" or not live)
                for side, t in g["tickers"].items()}

    async def listen(self) -> None:
        """Kalshi's stream. Whenever it is down, prices() and trades() ask instead."""
        def on_book(ticker: str, asks: list, bids: list) -> None:
            self.heard[ticker] = asks[:10]
            self.queues[ticker] = bids[:10]
            self.streamed.add(ticker)

        def on_trade(ticker: str, name: str, trade: list) -> None:
            newest, seen = self.traded
            if name not in seen:
                if len(seen) > 50000:
                    seen.clear()
                seen.add(name)
                self.traded = max(newest, trade[3]), seen
                self.fresh.setdefault(ticker, []).append(trade)
        wait = 1
        while True:
            began = time.time()
            try:
                await stream.listen(self.key, self.tickers, on_book, on_trade)
            except Exception as e:
                self.errors["stream"] = self.errors.get("stream", 0) + 1
                log.warning("Kalshi's stream: %r; asking for prices meanwhile", e)
            finally:
                self.heard.clear()
                self.streamed.clear()
            wait = 1 if time.time() - began > 60 else min(wait * 2, 300)
            await asyncio.sleep(wait)

    async def pass_on(self) -> None:
        """Hand over what the stream sent since the last look, 50 times a second."""
        wanted = self.tickers()
        found: dict[str, dict] = {}
        for ticker, asks in self.heard.items():
            if ticker in wanted:
                game, side = wanted[ticker]
                found.setdefault(game, {})[side] = asks
        self.show_books(found, 1, tops=True)
        fresh, self.fresh = self.fresh, {}
        trades: dict[str, list] = {}
        for ticker, rows in fresh.items():
            if ticker in wanted:
                game, side = wanted[ticker]
                if self.games[game]["state"] == "in":
                    trades.setdefault(game, []).extend([side, *r] for r in rows)
        for game, rows in trades.items():
            self.emit("trades", game=game, rows=sorted(rows, key=lambda r: r[4]))

    def show_books(self, found: dict[str, dict], again: float, tops: bool = False) -> None:
        """Record books that changed, and unchanged ones after `again` seconds to show
        they're current. With tops, only a new best price counts as a change."""
        for game, book in found.items():
            if len(book) < 2:
                continue
            if not self.games[game].get("tipped") and book["home"] and book["away"]:
                self.games[game]["market"] = feeds.market_line(
                    book["home"][0][0], book["away"][0][0]), time.time()
            old, when = self.books.get(game, (None, 0))
            key = [[a[0] for a in book[s][:1]] for s in ("home", "away")] if tops else book
            was = old and ([[a[0] for a in old[s][:1]] for s in ("home", "away")]
                           if tops else old)
            if key != was or time.time() - when > again:
                self.books[game] = book, time.time()
                self.emit("book", game=game, **book)
                # Who would be ahead of an order of ours. Nothing trades on this; it is
                # kept to learn which orders would really have been filled.
                tickers = self.games[game]["tickers"] or {}
                queues = {s: self.queues.get(t, []) for s, t in tickers.items()}
                if any(queues.values()):
                    self.emit("bids", game=game, **queues)

    async def prices(self) -> None:
        wanted = {t: v for t, v in self.tickers().items() if t not in self.heard}
        names = sorted(wanted)
        for i in range(0, len(names), 100):
            d = await self.get(feeds.KALSHI + "/markets/orderbooks",
                               [("tickers", t) for t in names[i:i + 100]])
            found: dict[str, dict] = {}
            for b in (d or {}).get("orderbooks", []):
                if b["ticker"] in wanted:
                    game, side = wanted[b["ticker"]]
                    found.setdefault(game, {})[side] = feeds.asks(b)[:10]
                    self.queues[b["ticker"]] = feeds.bids(b)[:10]
            self.show_books(found, 3)

    async def trades(self) -> None:
        """Trades in our games. One request covers all of Kalshi, newest first,
        which costs less than asking about each market."""
        wanted = self.tickers(live=True)
        if not set(wanted) - self.streamed:
            return
        newest, seen = self.traded
        since = max(newest - 2, time.time() - 20)
        found, ids, params = {}, set(), {"limit": 1000, "min_ts": int(since)}
        whole = False  # if a page is missing, go back for it next time
        for _ in range(4):
            d = await self.get(feeds.KALSHI + "/markets/trades", params)
            rows = (d or {}).get("trades") or []
            for row in rows:  # newest first
                ticker, trade = feeds.trade(row)
                newest = max(newest, trade[3])
                ids.add(row["trade_id"])
                if (ticker in wanted and row["trade_id"] not in self.traded[1]
                        and not row.get("is_block_trade")):
                    self.traded[1].add(row["trade_id"])
                    game, side = wanted[ticker]
                    found.setdefault(game, []).append([side, *trade])
            whole = d is not None and (not rows or not d.get("cursor") or trade[3] < since)
            if whole or d is None:
                break
            params["cursor"] = d["cursor"]
        seen = self.traded[1]  # the stream may have added some meanwhile
        self.traded = (newest if whole else self.traded[0],
                       ids | (seen if len(seen) < 20000 else set()))
        for game, rows in found.items():
            self.emit("trades", game=game, rows=sorted(rows, key=lambda r: r[4]))

    def upload(self) -> None:
        """A file per run and day, so a restart never overwrites an earlier one."""
        import boto3  # only needed in the cloud
        s3 = boto3.client("s3")
        for path in self.out.glob("*.jsonl"):
            size = path.stat().st_size
            if self.uploaded.get(path) == size:
                continue
            packed = path.with_suffix(".jsonl.gz")
            with path.open("rb") as a, gzip.open(packed, "wb") as b:
                shutil.copyfileobj(a, b)
            s3.upload_file(str(packed), self.bucket, f"{self.run_name}/{packed.name}")
            packed.unlink()
            self.uploaded[path] = size
            if time.time() - path.stat().st_mtime > 6 * 3600:
                path.unlink()  # an earlier day, safely stored

    async def save(self) -> None:
        if self.bucket:
            await asyncio.to_thread(self.upload)

    async def status(self) -> None:
        live = [g for g in self.games.values() if g["state"] == "in"]
        log.info("%d live, %d with Kalshi prices, errors %s", len(live),
                 sum(bool(g["tickers"]) for g in live), self.errors or "none")
        if self.trader:
            log.info("paper trades %s", self.trader.summary())

    async def run(self, hours: float | None) -> None:
        await asyncio.gather(self.load_kalshi(),
                             *([self.load_ncaa()] if self.league == feeds.MEN else []),
                             return_exceptions=True)
        loops = [(5, self.scoreboard), (1, self.prices), (0.125 if self.key else 0.5, self.live), (60, self.status),
                 (600, self.load_kalshi), (600, self.save)]
        if self.league == feeds.MEN:
            loops += [(900, self.load_ncaa), (2, self.trades)]
        if self.key:
            loops.append((0.02, self.pass_on))
        stop = asyncio.Event()
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
        orders = [self.desk.run()] if self.desk else []
        work = asyncio.gather(self.follow(), *orders, *([self.listen()] if self.key else []), *(self.every(s, call) for s, call in loops))
        try:
            await asyncio.wait_for(stop.wait(), hours and hours * 3600)
        except asyncio.TimeoutError:
            pass
        finally:
            for task in (work, *self.tasks.values()):
                task.cancel()
            await asyncio.gather(work, *self.tasks.values(), return_exceptions=True)
            if self.desk:
                await self.desk.shut()
            await self.save()


async def start(a) -> None:
    a.out.mkdir(parents=True, exist_ok=True)
    trader = Trader(Bundle.load(a.models)) if Trader and a.league == feeds.MEN else None
    limits = httpx.Limits(max_connections=60)
    async with httpx.AsyncClient(timeout=8, limits=limits) as client:
        recorder = Recorder(client, a.out, a.league, trader)
        if a.trade != "off":
            from .live import desk
            recorder.desk = desk(a.trade, client, trader, a.out)
        await recorder.run(a.hours)
    if trader:
        print(json.dumps(trader.summary(), indent=1))


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--league", choices=list(feeds.SERIES), default=feeds.MEN)
    args.add_argument("--hours", type=float)
    args.add_argument("--trade", choices=("off", "demo", "real"), default="off",
                      help="place orders on Kalshi; see winprob/live.py")
    args.add_argument("--models", type=Path, default=Path("models"))
    args.add_argument("--out", type=Path, default=Path("data/live"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        asyncio.run(start(args.parse_args()))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
