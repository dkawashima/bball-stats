"""Kalshi's WebSocket: every order book change and trade as it happens.

    python -m winprob.stream      # can we log in, and how late are messages?

It needs an API key even for public prices. Make a read-only one: this program
only listens, and never sends an order. The key comes from two environment
variables, KALSHI_KEY_ID and KALSHI_PRIVATE_KEY (the PEM text, or the path of a
file holding it).
"""
import asyncio
import base64
import json
import os
import re
import time
from pathlib import Path

import websockets
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding

URL = "wss://external-api-ws.kalshi.com/trade-api/ws/v2"
PATH = "/trade-api/ws/v2"


def private_key(text: str):
    """Settings pages often squash a PEM onto one line, so rebuild the lines."""
    if "-----" not in text:
        text = Path(text).read_text()
    kind, body = re.search(r"-----BEGIN ([A-Z ]+)-----(.*?)-----END", text, re.S).groups()
    body = re.sub(r"\\n|\s", "", body)
    lines = "\n".join(body[i:i + 64] for i in range(0, len(body), 64))
    pem = f"-----BEGIN {kind}-----\n{lines}\n-----END {kind}-----\n"
    return serialization.load_pem_private_key(pem.encode(), None)


def login() -> tuple | None:
    """(key id, private key), or None when no key is set."""
    name, text = os.getenv("KALSHI_KEY_ID"), os.getenv("KALSHI_PRIVATE_KEY")
    return (name.strip(), private_key(text)) if name and text else None


def headers(name: str, key, now: float, method: str = "GET", path: str = PATH) -> dict:
    stamp = str(int(now * 1000))
    text = f"{stamp}{method}{path}".encode()
    if isinstance(key, ed25519.Ed25519PrivateKey):
        signed = key.sign(text)
    else:
        signed = key.sign(text, padding.PSS(padding.MGF1(hashes.SHA256()),
                                            padding.PSS.DIGEST_LENGTH), hashes.SHA256())
    return {"KALSHI-ACCESS-KEY": name, "KALSHI-ACCESS-TIMESTAMP": stamp,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signed).decode()}


class Lost(Exception):
    """We missed a message, so the books can't be trusted."""


class Books:
    """Order books kept up to date, message by message."""

    def __init__(self):
        self.levels: dict[str, dict] = {}  # ticker: {"yes": {price: contracts}, "no": ...}
        self.seen: dict[int, int] = {}  # last message number, by subscription

    def apply(self, message: dict) -> str | None:
        """Returns the ticker whose book changed."""
        kind, sid, seq = message.get("type"), message.get("sid"), message.get("seq")
        if kind not in ("orderbook_snapshot", "orderbook_delta"):
            # Its answer when we add markets to a subscription is numbered too.
            if sid in self.seen and seq == self.seen[sid] + 1:
                self.seen[sid] = seq
            return None
        if sid in self.seen and seq != self.seen[sid] + 1:
            raise Lost(f"message {seq} came after {self.seen[sid]}")
        self.seen[sid] = seq
        m = message["msg"]
        ticker = m["market_ticker"]
        if kind == "orderbook_snapshot":
            self.levels[ticker] = {side: {round(float(p), 4): float(n) for p, n in
                                          m.get(f"{side}_dollars_fp") or []}
                                   for side in ("yes", "no")}
            return ticker
        if ticker not in self.levels:
            raise Lost(f"a change to {ticker} before its book")
        side, price = self.levels[ticker][m["side"]], round(float(m["price_dollars"]), 4)
        left = round(side.get(price, 0.0) + float(m["delta_fp"]), 2)
        if left > 0:
            side[price] = left
        else:
            side.pop(price, None)
        return ticker

    def asks(self, ticker: str) -> list[list[float]]:
        """[[price, contracts]] to buy Yes, cheapest first, like feeds.asks."""
        return sorted([round(1 - p, 4), n] for p, n in self.levels[ticker]["no"].items())

    def bids(self, ticker: str) -> list[list[float]]:
        """[[price, contracts]] waiting to buy Yes, best first, like feeds.bids."""
        return sorted(([p, n] for p, n in self.levels[ticker]["yes"].items()), reverse=True)


def trade(m: dict) -> list:
    """[Yes price, contracts, side the taker bought, time], like feeds.trade."""
    return [round(float(m["yes_price_dollars"]), 4), float(m["count_fp"]),
            m["taker_outcome_side"], m["ts_ms"] / 1000]


async def listen(who: tuple, tickers, on_book, on_trade, url: str = URL) -> None:
    """tickers() is the markets wanted now; it is checked every second. Calls
    on_book(ticker, asks, bids) and on_trade(ticker, id, trade). Raises when the
    connection ends or we miss something."""
    async with websockets.connect(url, additional_headers=headers(*who, time.time()),
                                  max_size=None, open_timeout=10, ping_interval=3,
                                  ping_timeout=3) as ws:
        books, asked, n = Books(), set(), 0

        async def subscribe():
            nonlocal n
            while True:
                new = sorted(set(tickers()) - asked)[:200]
                if new:
                    for channel in ("orderbook_delta", "trade"):
                        n += 1
                        await ws.send(json.dumps({"id": n, "cmd": "subscribe", "params": {
                            "channels": [channel], "market_tickers": new}}))
                    asked.update(new)
                await asyncio.sleep(1)

        async def read():
            async for raw in ws:
                message = json.loads(raw)
                kind = message.get("type")
                if kind == "trade":
                    m = message["msg"]
                    if not m.get("is_block_trade"):  # agreed privately, off the book
                        on_trade(m["market_ticker"], m["trade_id"], trade(m))
                elif kind in ("error", "unsubscribed"):
                    raise Lost(f"{kind}: {message.get('msg')}")
                elif ticker := books.apply(message):
                    on_book(ticker, books.asks(ticker), books.bids(ticker))
            raise Lost("Kalshi closed the connection")
        jobs = [asyncio.ensure_future(subscribe()), asyncio.ensure_future(read())]
        try:
            done, _ = await asyncio.wait(jobs, return_when=asyncio.FIRST_EXCEPTION)
            for job in done:
                job.result()
        finally:
            for job in jobs:
                job.cancel()


async def check(seconds: float = 30) -> None:
    import httpx

    from .feeds import KALSHI
    who = login()
    if who is None:
        raise SystemExit("Set KALSHI_KEY_ID and KALSHI_PRIVATE_KEY first.")
    async with httpx.AsyncClient(timeout=10) as client:
        rows = (await client.get(KALSHI + "/markets/trades", params={"limit": 1000})).json()
    busy = {}
    for t in rows["trades"]:
        busy[t["ticker"]] = busy.get(t["ticker"], 0) + 1
    names, late, books = sorted(busy, key=busy.get)[-20:], [], [0]
    try:
        await asyncio.wait_for(listen(
            who, lambda: names, lambda *_: books.__setitem__(0, books[0] + 1),
            lambda _, __, t: late.append(time.time() - t[3])), seconds)
    except asyncio.TimeoutError:
        pass
    late.sort()
    print(f"logged in; {books[0]} book updates and {len(late)} trades in {seconds:.0f} seconds"
          + (f"; trades arrived {1000 * late[len(late) // 2]:.0f} ms after they happened "
             "(median, by this machine's clock)" if late else ""))


if __name__ == "__main__":
    asyncio.run(check())
