"""Level-3 limit order book and the on-disk archive format.

Prices are integer cents and amounts integer satoshis, so replay is exact.

Archive segments are gzip CSV files. Each one starts with a full book snapshot
and is therefore replayable on its own:

    S,<exchange_us>,<recv_us>,<reason>       snapshot starts (start|resync|hour)
    B,<order_id>,<side>,<price>,<amount>     one resting order, in queue order
    E                                        snapshot ends
    N|C|D,<exchange_us>,<recv_us>,<order_id>,<side>,<price>,<amount>
    T,<exchange_us>,<recv_us>,<price>,<amount>,<taker_side>,<buy_id>,<sell_id>

side: 0 = bid, 1 = ask. taker_side: 0 = buyer was the aggressor, 1 = seller.
"""

import gzip
import heapq
import os
import zlib
from pathlib import Path

BID, ASK = 0, 1
CENTS = 100
SATOSHI = 100_000_000
VENUE = "Bitstamp"
PAIR = "btceur"

ARCHIVE_DIR = Path(
    os.environ.get("FINANCE1_ORDERBOOK_DIR", Path.home() / "finance1-orderbook")
) / f"{VENUE.lower()}_{PAIR}"
LIVE_FILE = (
    Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "finance1-orderbook-live.json"
)


class OrderBook:
    def __init__(self):
        self.clear()

    def clear(self):
        self.orders = {}  # id -> (side, price)
        self.levels = ({}, {})  # price -> {id: amount}, insertion order = queue
        self._heaps = ([], [])

    def set(self, order_id, side, price, amount):
        known = self.orders.get(order_id)
        if known is not None:
            if known == (side, price):
                if amount > 0:
                    self.levels[side][price][order_id] = amount
                else:
                    self.remove(order_id)
                return
            self.remove(order_id)
        if amount <= 0 or price <= 0:
            return
        level = self.levels[side].get(price)
        if level is None:
            self.levels[side][price] = {order_id: amount}
            heapq.heappush(self._heaps[side], -price if side == BID else price)
        else:
            level[order_id] = amount
        self.orders[order_id] = (side, price)

    def remove(self, order_id):
        known = self.orders.pop(order_id, None)
        if known is None:
            return
        side, price = known
        level = self.levels[side][price]
        del level[order_id]
        if not level:
            del self.levels[side][price]

    def best(self, side):
        heap, levels = self._heaps[side], self.levels[side]
        while heap:
            price = -heap[0] if side == BID else heap[0]
            if price in levels:
                return price
            heapq.heappop(heap)
        return None

    def top(self, side, count):
        """Best `count` levels as (price, amount)."""
        levels = self.levels[side]
        prices = (heapq.nlargest if side == BID else heapq.nsmallest)(count, levels)
        return [(price, sum(levels[price].values())) for price in prices]

    def snapshot(self):
        for side in (BID, ASK):
            for price, level in self.levels[side].items():
                for order_id, amount in level.items():
                    yield order_id, side, price, amount


def segments(start_us=0):
    """Archive files in time order that may hold events at or after start_us."""
    files = sorted(ARCHIVE_DIR.glob("*/*.csv.gz"))
    if not start_us:
        return files
    starts = [int(path.name.split("-")[0]) * 1_000_000 for path in files]
    return [
        path
        for index, path in enumerate(files)
        if index + 1 == len(files) or starts[index + 1] > start_us
    ]


def read_rows(path):
    """Yield split rows. The segment being written has no gzip trailer yet."""
    with gzip.open(path, "rt") as handle:
        try:
            for line in handle:
                if line.endswith("\n"):
                    yield line[:-1].split(",")
        except (EOFError, zlib.error):
            return
