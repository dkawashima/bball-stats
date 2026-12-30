import asyncio
import base64

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ed25519

from winprob import feeds, stream
from winprob.recorder import Recorder


def ask(tmp_path, key, url, status=200):
    seen = []

    def answer(request):
        seen.append(request)
        return httpx.Response(status, json={"ok": 1})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as c:
            r = Recorder(c, tmp_path)
            r.key = key
            return r, [await r.get(url, [("milestone_ids", "a")]) for _ in range(2)]
    return seen, *asyncio.run(go())


def test_kalshi_requests_are_signed_and_others_never_are(tmp_path):
    key = ed25519.Ed25519PrivateKey.generate()
    (r, _), _, out = ask(tmp_path, ("id", key), feeds.KALSHI + "/live_data/batch")
    assert out == [{"ok": 1}] * 2 and r.url.host == "external-api-read.kalshi.com"
    assert r.url.params["milestone_ids"] == "a"
    text = r.headers["KALSHI-ACCESS-TIMESTAMP"] + "GET/trade-api/v2/live_data/batch"
    key.public_key().verify(base64.b64decode(r.headers["KALSHI-ACCESS-SIGNATURE"]),
                            text.encode())
    for who, url in ((None, feeds.KALSHI + "/live_data/batch"),
                     (("id", key), feeds.ESPN + "x/scoreboard")):
        (r, _), _, _ = ask(tmp_path, who, url)
        assert str(r.url).startswith(url)
        assert not any(h.lower().startswith("kalshi") for h in r.headers)


def test_a_limit_pauses_everything_but_prices(tmp_path):
    key = ed25519.Ed25519PrivateKey.generate()
    seen, r, out = ask(tmp_path, ("id", key), feeds.KALSHI + "/live_data/batch", 429)
    assert out == [None, None] and len(seen) == 1
    assert r.errors == {"external-api-read.kalshi.com": 1}


def test_live_scores_are_asked_for_less_often_with_many_games(tmp_path):
    for games, asked in ((15, 3), (16, 1)):
        r, n = Recorder(None, tmp_path), []
        r.games = {str(i): {"milestone": {"id": str(i)}, "state": "in"} for i in range(games)}

        async def get(url, params=None):
            n.append(url)
        r.get = get

        async def go():
            for _ in range(3):
                await r.live()
        asyncio.run(go())
        assert len(n) == asked


def test_adding_markets_does_not_look_like_a_lost_message():
    def book(seq, ticker):
        return {"type": "orderbook_snapshot", "sid": 1, "seq": seq,
                "msg": {"market_ticker": ticker}}
    b = stream.Books()
    b.apply(book(1, "A"))
    assert b.apply({"type": "ok", "id": 2, "sid": 1, "seq": 2, "msg": {}}) is None
    assert b.apply(book(3, "B")) == "B"
    with pytest.raises(stream.Lost):  # a real gap still counts
        b.apply(book(5, "B"))


def test_a_full_disk_leaves_no_broken_line(tmp_path, monkeypatch):
    r, path = Recorder(None, tmp_path), tmp_path / "a.jsonl"
    r.write(path, '{"a":1}')
    real = type(path).open

    class Full:
        def __init__(self, f):
            self.f = f

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.f.close()

        def write(self, text):
            self.f.write(text[:3])
            self.f.flush()
            raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(type(path), "open", lambda p, mode: Full(real(p, mode)))
        r.write(path, '{"b":2}')
    assert r.errors["disk"] == 1
    r.write(path, '{"c":3}')
    assert path.read_text() == '{"a":1}\n{"c":3}\n'
