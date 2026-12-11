"""Record every public order event of Bitstamp BTC/EUR, around the clock.

Runs as its own service so that restarting the API never interrupts the
archive:  python -m backend.orderbook_recorder
"""

import asyncio
import gzip
import json
import os
import shutil
import signal
import time
import urllib.request
import zlib
from collections import deque

import websockets

from backend.orderbook import (
    ARCHIVE_DIR, ASK, BID, CENTS, LIVE_FILE, PAIR, SATOSHI, VENUE, OrderBook,
)

WS_URL = "wss://ws.bitstamp.net"
REST_URL = f"https://www.bitstamp.net/api/v2/order_book/{PAIR}/?group=2"
MIN_FREE_BYTES = 50 * 1024**3
CHECK_SECONDS = 600
COLUMN_SECONDS = 2
COLUMNS = 450
BIN_CENTS = 4 * CENTS
HALF_BINS = 30


def cents(value):
    return round(float(value) * CENTS)


def satoshi(value):
    return round(float(value) * SATOSHI)


def fetch_rest():
    request = urllib.request.Request(REST_URL, headers={"User-Agent": "orderbook-recorder"})
    with urllib.request.urlopen(request, timeout=15) as response:
        data = json.load(response)
    orders = []
    for side, key in ((BID, "bids"), (ASK, "asks")):
        for price, amount, order_id in data[key]:
            orders.append((int(order_id), side, cents(price), satoshi(amount)))
    return int(data["microtimestamp"]), orders


class Archive:
    def __init__(self):
        self.handle = None
        self.hour = None
        self.paused = False

    def open(self, book, exchange_us, reason):
        self.close()
        now = time.time()
        self.hour = int(now // 3600)
        self.paused = False
        ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(ARCHIVE_DIR).free < MIN_FREE_BYTES:
            self.paused = True
            print("Archive paused: less than 50 GB free", flush=True)
            return
        folder = ARCHIVE_DIR / time.strftime("%Y-%m-%d", time.gmtime(now))
        folder.mkdir(exist_ok=True)
        self.handle = gzip.open(folder / f"{int(now)}-{reason}.csv.gz", "wb", compresslevel=6)
        rows = [f"S,{exchange_us},{int(now * 1e6)},{reason}"]
        rows += [f"B,{i},{s},{p},{a}" for i, s, p, a in book.snapshot()]
        rows.append("E\n")
        self.handle.write("\n".join(rows).encode())

    def write(self, row):
        if self.handle:
            self.handle.write(row.encode())

    def flush(self):
        if self.handle:
            self.handle.flush(zlib.Z_SYNC_FLUSH)

    def close(self):
        if self.handle:
            self.handle.close()
            self.handle = None


class Recorder:
    def __init__(self):
        self.book = OrderBook()
        self.archive = Archive()
        self.buffer = None
        self.synced = False
        self.last_us = 0
        self.events = deque()
        self.deleted = deque(maxlen=5000)
        self.trades = deque(maxlen=40)
        self.pending_trades = []
        self.columns = deque(maxlen=COLUMNS)
        self.integrity = None
        self.resyncs = -1
        self.last_message = time.time()
        self.archive_stats = (0, 0, None)

    # -- feed ---------------------------------------------------------------

    def on_message(self, message):
        event, data = message.get("event"), message.get("data")
        self.last_message = time.time()
        if event == "bts:request_reconnect":
            raise ConnectionError("Bitstamp asked for a reconnect")
        if event not in ("order_created", "order_changed", "order_deleted", "trade"):
            return
        recv = int(time.time() * 1e6)
        if self.buffer is not None:
            self.buffer.append((event, data, recv))
        else:
            self.apply(event, data, recv)

    def apply(self, event, data, recv):
        exchange_us = int(data["microtimestamp"])
        self.last_us = exchange_us
        self.events.append(recv)
        price, amount = cents(data["price_str"]), satoshi(data["amount_str"])
        if event == "trade":
            taker = data["type"]
            self.archive.write(
                f"T,{exchange_us},{recv},{price},{amount},{taker},"
                f"{data['buy_order_id']},{data['sell_order_id']}\n"
            )
            trade = [exchange_us // 1000, price / CENTS, amount / SATOSHI, taker]
            self.trades.append(trade)
            self.pending_trades.append(trade)
            return
        order_id, side = int(data["id_str"]), data["order_type"]
        kind = {"order_created": "N", "order_changed": "C", "order_deleted": "D"}[event]
        self.archive.write(f"{kind},{exchange_us},{recv},{order_id},{side},{price},{amount}\n")
        if kind == "D":
            self.book.remove(order_id)
            self.deleted.append(order_id)
        else:
            self.book.set(order_id, side, price, amount)

    async def sync(self, reason):
        self.synced = False
        if self.buffer is None:
            self.buffer = []
        for _ in range(8):
            await asyncio.sleep(1.5)
            snapshot_us, orders = await asyncio.to_thread(fetch_rest)
            if self.buffer and int(self.buffer[0][1]["microtimestamp"]) < snapshot_us:
                break
        else:
            raise ConnectionError("No usable order book snapshot")
        self.book.clear()
        for order in orders:
            self.book.set(*order)
        buffered, self.buffer = self.buffer, None
        self.archive.open(self.book, snapshot_us, reason)
        for event, data, recv in buffered:
            # Order events only carry milliseconds; replaying one twice is harmless.
            if int(data["microtimestamp"]) >= snapshot_us - 2000:
                self.apply(event, data, recv)
        self.resyncs += 1
        self.synced = True
        print(f"Synced ({reason}): {len(self.book.orders)} orders", flush=True)

    async def check(self):
        """Compare our book with the exchange's own snapshot."""
        _, orders = await asyncio.to_thread(fetch_rest)
        await asyncio.sleep(1)
        bids = [o for o in orders if o[1] == BID][:150]
        asks = [o for o in orders if o[1] == ASK][:150]
        recent = set(self.deleted)
        sample = bids + asks
        missing = sum(o[0] not in self.book.orders and o[0] not in recent for o in sample)
        self.integrity = 1 - missing / max(1, len(sample))
        # A marketable order crosses the book for an instant; a stale one stays.
        for _ in range(4):
            bid, ask = self.book.best(BID), self.book.best(ASK)
            crossed = bid is not None and ask is not None and bid >= ask
            if not crossed:
                break
            await asyncio.sleep(1)
        if self.integrity < 0.97 or crossed:
            print(f"Book check failed: {self.integrity:.3f} crossed={crossed}", flush=True)
            await self.sync("resync")

    async def feed(self):
        delay = 1
        while True:
            try:
                async with websockets.connect(WS_URL, max_size=None, open_timeout=15) as socket:
                    self.buffer = []
                    for channel in ("live_orders", "live_trades"):
                        await socket.send(json.dumps({
                            "event": "bts:subscribe",
                            "data": {"channel": f"{channel}_{PAIR}"},
                        }))

                    async def receive():
                        while True:
                            raw = await asyncio.wait_for(socket.recv(), 45)
                            self.on_message(json.loads(raw))

                    async def supervise():
                        await self.sync("start")
                        while True:
                            await asyncio.sleep(CHECK_SECONDS)
                            await self.check()

                    async with asyncio.TaskGroup() as group:
                        group.create_task(receive())
                        group.create_task(supervise())
            except asyncio.CancelledError:
                raise
            except BaseException as error:
                if not isinstance(error, Exception) and not isinstance(error, BaseExceptionGroup):
                    raise
                delay = 1 if self.synced else min(60, delay * 2)
                self.synced = False
                print(f"Feed interrupted: {error!r}; retry in {delay}s", flush=True)
                self.archive.close()
                await asyncio.sleep(delay)

    # -- live view ----------------------------------------------------------

    def column(self, bid, ask):
        mid = (bid + ask) / 2
        base = int(mid // BIN_CENTS) - HALF_BINS
        bins = [0] * (2 * HALF_BINS + 1)
        for side in (BID, ASK):
            for price, level in self.book.levels[side].items():
                index = price // BIN_CENTS - base
                if 0 <= index < len(bins):
                    bins[index] += sum(level.values())
        column = {
            "t": int(time.time() * 1000),
            "mid": mid / CENTS,
            "base": base * BIN_CENTS / CENTS,
            "bins": [round(amount / SATOSHI, 2) for amount in bins],
            "trades": self.pending_trades,
        }
        self.pending_trades = []
        return column

    def scan_archive(self):
        files = sorted(ARCHIVE_DIR.glob("*/*.csv.gz"))
        size = sum(path.stat().st_size for path in files)
        # Segments are back to back; add up start-to-last-write of each file.
        seconds = sum(
            max(0, path.stat().st_mtime - int(path.name.split("-")[0])) for path in files
        )
        first = int(files[0].name.split("-")[0]) if files else None
        self.archive_stats = (size, seconds / 3600, first)

    def write_live(self):
        bid, ask = self.book.best(BID), self.book.best(ASK)
        if not self.synced or bid is None or ask is None or bid >= ask:
            return
        while self.events and self.events[0] < (time.time() - 60) * 1e6:
            self.events.popleft()
        if not self.columns or time.time() * 1000 - self.columns[-1]["t"] >= COLUMN_SECONDS * 1000 - 50:
            self.columns.append(self.column(bid, ask))
        size, hours, first = self.archive_stats
        payload = {
            "venue": VENUE,
            "pair": "BTC/EUR",
            "updated": int(time.time() * 1000),
            "binSize": BIN_CENTS / CENTS,
            "bids": [[p / CENTS, round(a / SATOSHI, 6)] for p, a in self.book.top(BID, 200)],
            "asks": [[p / CENTS, round(a / SATOSHI, 6)] for p, a in self.book.top(ASK, 200)],
            "trades": list(self.trades)[::-1],
            "orders": len(self.book.orders),
            "eventsPerSecond": round(len(self.events) / 60, 1),
            "archive": {
                "bytes": size,
                "hours": round(hours, 2),
                "since": first,
                "paused": self.archive.paused,
                "integrity": self.integrity,
            },
            "columns": list(self.columns),
        }
        temporary = LIVE_FILE.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, separators=(",", ":")))
        os.replace(temporary, LIVE_FILE)

    async def publish(self):
        tick = 0
        while True:
            try:
                self.write_live()
                if tick % 5 == 0:
                    self.archive.flush()
                if tick % 60 == 0:
                    await asyncio.to_thread(self.scan_archive)
                if self.synced and int(time.time() // 3600) != self.archive.hour:
                    self.archive.open(self.book, self.last_us, "hour")
            except OSError as error:
                print(f"Write failed: {error!r}", flush=True)
            tick += 1
            await asyncio.sleep(1)


async def main():
    recorder = Recorder()
    tasks = [asyncio.create_task(recorder.feed()), asyncio.create_task(recorder.publish())]
    loop = asyncio.get_running_loop()
    for name in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(name, lambda: [task.cancel() for task in tasks])
    try:
        await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        pass
    finally:
        recorder.archive.close()


if __name__ == "__main__":
    asyncio.run(main())
