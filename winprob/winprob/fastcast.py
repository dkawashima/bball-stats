"""ESPN's own push feed, the one its live pages use, over a WebSocket.

    python -m winprob.fastcast                # can this machine reach it?
    python -m winprob.fastcast --topic gp-mens-college-basketball-401925784

It needs no login, but ESPN doesn't document it and could change it. It uses
port 9573, which some cloud sandboxes and office networks don't let through.
A message says what changed in a document as JSON Patch operations; the recorder
uses each one as a signal to fetch the plays at once.
"""
import argparse
import asyncio
import base64
import json
import time
import zlib

import httpx
import websockets

HOST = "https://fastcast.semfs.engsvc.go.com/public/websockethost"


def topic(league: str, game: str) -> str:
    return f"gp-{league}-{game}"


def unpack(payload):
    """The payload is JSON; large ones are also compressed."""
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            return payload
    if isinstance(payload, dict) and payload.get("~c") and isinstance(payload.get("pl"), str):
        payload = payload | {"pl": json.loads(zlib.decompress(base64.b64decode(payload["pl"])))}
    return payload


async def listen(topics: asyncio.Queue, handle) -> None:
    """Subscribe to each topic put in the queue; handle(topic, message) for every
    update. Raises when the connection ends."""
    async with httpx.AsyncClient(timeout=10) as client:
        h = (await client.get(HOST)).raise_for_status().json()
    url = (f"wss://{h['ip']}:{h['securePort']}/FastcastService/pubsub/profiles/12000"
           f"?TrafficManager-Token={h['token']}")
    async with websockets.connect(url, max_size=None, open_timeout=10) as ws:
        await ws.send(json.dumps({"op": "C"}))
        session = None
        while session is None:
            hello = json.loads(await asyncio.wait_for(ws.recv(), 10))
            session = hello.get("sid") if hello.get("op") == "C" else None

        async def subscribe():
            while True:
                await ws.send(json.dumps({"op": "S", "sid": session, "tc": await topics.get()}))
        asking = asyncio.create_task(subscribe())
        try:
            async for raw in ws:
                message = json.loads(raw)
                if message.get("tc"):
                    handle(message["tc"], message)
        finally:
            asking.cancel()


async def check(name: str, seconds: float) -> None:
    topics, began = asyncio.Queue(), time.time()
    topics.put_nowait(name)

    def show(where, message):
        print(f"{time.time() - began:6.1f}s {where} {message.get('op')} "
              f"{json.dumps(unpack(message.get('pl')))[:300]}")
    try:
        await asyncio.wait_for(listen(topics, show), seconds)
    except asyncio.TimeoutError:
        print(f"connected for {seconds:.0f} seconds")
    except (OSError, httpx.HTTPError, websockets.WebSocketException) as e:
        raise SystemExit(f"could not stay connected: {e!r}")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--topic", default="event-topevents")
    args.add_argument("--seconds", type=float, default=20)
    a = args.parse_args()
    asyncio.run(check(a.topic, a.seconds))
