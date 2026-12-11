"""Market-making backtest on the recorded Level-3 order book.

Every strategy replays the same events. Quotes become active only after a
latency, are post-only, and respect queue position order by order:

* A trade through our price fills us, up to the traded size.
* A trade at our price fills us only if the resting order that traded arrived
  after ours. Bitstamp publishes its id, so this needs no estimate.
* A new resting order that would have crossed our quote fills us.

Bitstamp sends trades and order updates on separate channels, so a trade can
arrive before or after the order events it caused. Marketable orders are
therefore kept out of the book, and a new order counts as resting only once it
has survived REST_US without trading.

Nothing is fitted on data the strategy has not yet seen: volatility, fill
decay and the flow signal use only events before each decision. The first
WARMUP_SECONDS are used for estimation only.

Not modelled: how other participants would react to our quotes.

    python -m backend.market_making --hours 6      prints the result as JSON
"""

import argparse
import json
import math
import sys
import time
from collections import deque

import numpy as np

from backend.orderbook import ASK, BID, CENTS, SATOSHI, OrderBook, read_rows, segments

WARMUP_SECONDS = 600
SAMPLE_SECONDS = 1
DECISION_US = 200_000
GAP_SECONDS = 10
MARKOUTS = (1, 5, 15, 60)
SIGNAL_HORIZON = 5
BLOCK_SECONDS = 300
MAX_HALF_SPREAD_BPS = 50
REST_US = 250_000


class Market:
    """Causal market estimates, updated once per second."""

    def __init__(self):
        self.variance = None  # (cents per sqrt second)^2
        self.depth_sum = 0.0
        self.depth_count = 0
        self.flow = 0.0
        self.mids = deque(maxlen=SIGNAL_HORIZON + 1)
        self.features = deque(maxlen=SIGNAL_HORIZON + 1)
        # Recursive least squares with a little shrinkage, two features.
        self.xx = np.eye(2) * 50.0
        self.xy = np.zeros(2)
        self.beta = np.zeros(2)
        self.predictions = deque(maxlen=SIGNAL_HORIZON + 1)
        self.evaluated = []

    def break_series(self):
        self.mids.clear()
        self.features.clear()
        self.predictions.clear()
        self.flow = 0.0

    def on_trade(self, price, amount, taker, mid):
        self.depth_sum += abs(price - mid)
        self.depth_count += 1
        self.flow += math.sqrt(amount / SATOSHI) * (1 if taker == 0 else -1)

    @property
    def kappa(self):
        """Decay of fill probability per cent of distance from mid."""
        return self.depth_count / max(self.depth_sum, 1.0) if self.depth_count else 0.01

    def sample(self, mid, imbalance, evaluate):
        if self.mids:
            change = mid - self.mids[-1]
            square = change * change
            self.variance = square if self.variance is None else (
                self.variance + (square - self.variance) / 300
            )
        feature = np.array([imbalance, math.tanh(self.flow)])
        self.flow *= math.exp(-1 / 5)
        if len(self.mids) == self.mids.maxlen:
            past = self.features[0]
            outcome = (mid - self.mids[0]) / mid * 1e4
            if evaluate:
                self.evaluated.append((self.predictions[0], outcome))
            self.xx += np.outer(past, past)
            self.xy += past * outcome
            self.beta = np.linalg.solve(self.xx, self.xy)
        self.mids.append(mid)
        self.features.append(feature)
        self.predictions.append(float(self.beta @ feature))

    @property
    def signal_bps(self):
        return self.predictions[-1] if self.predictions else 0.0


class Quote:
    __slots__ = ("price", "remaining", "ahead")

    def __init__(self, price, remaining, ahead):
        self.price, self.remaining, self.ahead = price, remaining, ahead


class Strategy:
    def __init__(self, name, target, size, max_inventory, latency_us, requote_cents):
        self.name = name
        self.target = target
        self.size = size
        self.max_inventory = max_inventory
        self.latency_us = latency_us
        self.requote_cents = requote_cents
        self.quotes = [None, None]
        self.pending = [None, None]  # (active_at_us, price or None)
        self.inventory = 0  # satoshi
        self.cash = 0.0  # euro
        self.spread_pnl = 0.0
        self.volume = 0.0
        self.fills = []  # (us, side, price, sats, mid)
        self.curve = []  # (us, equity, inventory)
        self.quoted = [0, 0]

    def cancel_all(self):
        self.quotes = [None, None]
        self.pending = [None, None]

    def decide(self, now, mid, market, book):
        bid, ask = self.target(self, mid, market, book)
        for side, price in ((BID, bid), (ASK, ask)):
            room = self.max_inventory - (self.inventory if side == BID else -self.inventory)
            if room < self.size:
                price = None
            pending = self.pending[side]
            quote = self.quotes[side]
            current = pending[1] if pending else (quote.price if quote else None)
            if price is None and current is None:
                continue
            refill = pending is None and quote is not None and quote.remaining < self.size
            if (
                price is not None and current is not None and not refill
                and abs(price - current) < self.requote_cents
            ):
                continue
            # One order message in flight per side keeps the latency honest.
            if pending is None:
                self.pending[side] = (now + self.latency_us, price)

    def activate(self, now, book):
        for side in (BID, ASK):
            pending = self.pending[side]
            if pending is None or now < pending[0]:
                continue
            price = pending[1]
            self.pending[side] = None
            self.quotes[side] = None
            if price is None:
                continue
            opposite = book.best(1 - side)
            if opposite is None or (price >= opposite if side == BID else price <= opposite):
                continue  # post-only order rejected
            # A fill may have used up the limit while the message was in flight.
            room = self.max_inventory - (self.inventory if side == BID else -self.inventory)
            if room < self.size:
                continue
            self.quotes[side] = Quote(price, self.size, frozenset(book.levels[side].get(price, ())))

    def fill(self, now, side, amount, mid):
        quote = self.quotes[side]
        amount = min(amount, quote.remaining)
        quote.remaining -= amount
        if quote.remaining <= 0:
            self.quotes[side] = None
        sign = 1 if side == BID else -1
        euros = quote.price / CENTS * amount / SATOSHI
        self.inventory += sign * amount
        self.cash -= sign * euros
        self.volume += euros
        self.spread_pnl += sign * (mid - quote.price) / CENTS * amount / SATOSHI
        self.fills.append((now, side, quote.price, amount, mid))

    def on_trade(self, now, price, amount, taker, maker_id, mid):
        side = BID if taker == 1 else ASK
        quote = self.quotes[side]
        if quote is None:
            return
        through = price < quote.price if side == BID else price > quote.price
        if through or (price == quote.price and maker_id not in quote.ahead):
            self.fill(now, side, amount, mid)

    def on_new_order(self, now, side, price, amount, mid):
        """A resting order on the other side that our quote would have met."""
        quote = self.quotes[1 - side]
        if quote is None:
            return
        if price >= quote.price if side == BID else price <= quote.price:
            self.fill(now, 1 - side, amount, mid)


def rounded(bid, ask):
    return math.floor(bid), math.ceil(ask)


def fixed_spread(half_bps):
    def target(strategy, mid, market, book):
        half = mid * half_bps / 1e4
        return rounded(mid - half, mid + half)
    return target


def join_touch(strategy, mid, market, book):
    return book.best(BID), book.best(ASK)


def avellaneda_stoikov(risk, horizon, use_signal=False):
    """Reservation price and optimal spread of Avellaneda & Stoikov (2008).

    Inventory is measured in order sizes. `risk` is the dimensionless risk
    aversion, so gamma = risk * kappa, which makes it independent of price
    units. A rolling horizon replaces the terminal time of the paper.
    """
    def target(strategy, mid, market, book):
        kappa = market.kappa
        gamma = risk * kappa
        variance = (market.variance or 0.0) * horizon
        lots = strategy.inventory / strategy.size
        fair = mid * (1 + market.signal_bps / 1e4) if use_signal else mid
        reservation = fair - lots * gamma * variance
        half = gamma * variance / 2 + math.log(1 + gamma / kappa) / gamma
        half = min(half, mid * MAX_HALF_SPREAD_BPS / 1e4)
        bid, ask = rounded(reservation - half, reservation + half)
        # Never pay through the touch: stay one tick inside it at most.
        return min(bid, book.best(ASK) - 1), max(ask, book.best(BID) + 1)
    return target


def replay(hours, strategies):
    """Run all strategies in one pass. Returns the market and mid samples."""
    start_us = int((time.time() - hours * 3600) * 1e6)
    book, market = OrderBook(), Market()
    mids = []  # (us, mid) once per second; None marks a data gap
    spreads, imbalances = [], []
    state = {"events": 0, "trades": 0, "gaps": 0, "market_volume": 0.0}
    next_sample = next_decision = trading_from = last = first = 0
    reseeding = False
    quoting = False
    mid = None
    marketable = {}  # id -> order that crossed the book on arrival
    fresh = deque()  # (due_us, id, side, price, amount, mid)
    takers = deque(maxlen=2000)

    def crosses(side, price):
        opposite = book.best(1 - side)
        return opposite is not None and (price >= opposite if side == BID else price <= opposite)

    def interrupt():
        nonlocal quoting
        state["gaps"] += 1
        market.break_series()
        mids.append((last, None))
        for strategy in strategies:
            strategy.cancel_all()
        quoting = False

    for path in segments(start_us):
        for row in read_rows(path):
            kind = row[0]
            if kind == "S":
                now = int(row[1])
                # Hourly files continue seamlessly; anything else is a break.
                if last and (row[3] != "hour" or now - last > GAP_SECONDS * 1_000_000):
                    interrupt()
                book.clear()
                marketable.clear()
                fresh.clear()
                mid = None
                reseeding = True
                continue
            if reseeding:
                if kind == "B":
                    book.set(int(row[1]), int(row[2]), int(row[3]), int(row[4]))
                elif kind == "E":
                    reseeding = False
                continue
            now = int(row[1])
            if last and now - last > GAP_SECONDS * 1_000_000:
                interrupt()
            live = now >= start_us
            if live and not first:
                first = now
                trading_from = now + WARMUP_SECONDS * 1_000_000
                next_sample = now
            last = max(last, now)
            state["events"] += live

            bid, ask = book.best(BID), book.best(ASK)
            valid = bid is not None and ask is not None and bid < ask
            if valid:
                mid = (bid + ask) / 2

            while fresh and now >= fresh[0][0]:
                _, order_id, side, price, amount, seen_mid = fresh.popleft()
                if quoting and book.orders.get(order_id) == (side, price) and order_id not in takers:
                    for strategy in strategies:
                        strategy.on_new_order(now, side, price, amount, seen_mid)

            if live and valid:
                for strategy in strategies:
                    if strategy.pending[0] or strategy.pending[1]:
                        strategy.activate(now, book)
                # Sample before applying the event: the state known until now.
                if now >= next_sample:
                    for order_id, order in list(marketable.items()):
                        if not crosses(order[0], order[1]):
                            book.set(order_id, *order)
                            del marketable[order_id]
                    next_sample = now - (now - first) % (SAMPLE_SECONDS * 1_000_000) + SAMPLE_SECONDS * 1_000_000
                    trading = now >= trading_from
                    bid_size = sum(a for _, a in book.top(BID, 5))
                    ask_size = sum(a for _, a in book.top(ASK, 5))
                    imbalance = (bid_size - ask_size) / (bid_size + ask_size)
                    market.sample(mid, imbalance, trading)
                    mids.append((now, mid))
                    spreads.append((ask - bid) / mid * 1e4)
                    imbalances.append(imbalance)
                    if trading:
                        quoting = True
                        for strategy in strategies:
                            equity = strategy.cash + strategy.inventory / SATOSHI * mid / CENTS
                            strategy.curve.append((now, equity, strategy.inventory))
                            strategy.quoted[0] += all(strategy.quotes)
                            strategy.quoted[1] += 1
                if quoting and now >= next_decision:
                    next_decision = now + DECISION_US
                    for strategy in strategies:
                        strategy.decide(now, mid, market, book)

            if kind == "T":
                price, amount, taker = int(row[3]), int(row[4]), int(row[5])
                takers.append(int(row[6]) if taker == 0 else int(row[7]))
                if live and mid is not None:
                    state["trades"] += 1
                    state["market_volume"] += price / CENTS * amount / SATOSHI
                    market.on_trade(price, amount, taker, mid)
                    if quoting:
                        maker_id = int(row[6]) if taker == 1 else int(row[7])
                        for strategy in strategies:
                            strategy.on_trade(now, price, amount, taker, maker_id, mid)
            elif kind == "D":
                order_id = int(row[3])
                book.remove(order_id)
                marketable.pop(order_id, None)
            else:
                order_id, side = int(row[3]), int(row[4])
                price, amount = int(row[5]), int(row[6])
                if order_id not in book.orders and crosses(side, price):
                    marketable[order_id] = (side, price, amount)
                    continue
                marketable.pop(order_id, None)
                book.set(order_id, side, price, amount)
                if kind == "N" and quoting and any(
                    q and (price >= q.price if side == BID else price <= q.price)
                    for q in (strategy.quotes[1 - side] for strategy in strategies)
                ):
                    fresh.append((now + REST_US, order_id, side, price, amount, mid))

    state.update(first=first, last=last, trading_from=trading_from)
    return market, mids, spreads, imbalances, state


def block_interval(values):
    """95% bootstrap interval of the mean of independent blocks."""
    if len(values) < 8:
        return None
    values = np.asarray(values)
    draws = np.random.default_rng(7).choice(values, (4000, len(values))).mean(axis=1)
    return [float(x) for x in np.percentile(draws, [2.5, 97.5])]


def thin(points, count=500):
    step = max(1, math.ceil(len(points) / count))
    kept = points[::step]
    if points and kept[-1] is not points[-1]:
        kept = kept + [points[-1]]
    return kept


def summarize(strategy, mids, fee_bps):
    times = np.array([t for t, m in mids if m is not None])
    prices = np.array([m for t, m in mids if m is not None])
    gap_times = np.array([t for t, m in mids if m is None] + [np.iinfo(np.int64).max])

    markouts = []
    for seconds in MARKOUTS:
        total = weight = count = 0
        for now, side, price, amount, _ in strategy.fills:
            target = now + seconds * 1_000_000
            index = np.searchsorted(times, target)
            next_gap = gap_times[np.searchsorted(gap_times, now)]
            if index >= len(times) or next_gap < target:
                continue
            sign = 1 if side == BID else -1
            notional = price * amount
            total += sign * (prices[index] - price) / price * 1e4 * notional
            weight += notional
            count += 1
        markouts.append({
            "seconds": seconds,
            "bps": total / weight if weight else None,
            "fills": count,
        })

    gross = strategy.curve[-1][1] if strategy.curve else 0.0
    fees = strategy.volume * fee_bps / 1e4
    equities = np.array([e for _, e, _ in strategy.curve]) if strategy.curve else np.zeros(1)
    fill_notional = np.zeros(len(strategy.curve) or 1)
    if strategy.curve:
        curve_times = np.array([t for t, _, _ in strategy.curve])
        for now, _, price, amount, _ in strategy.fills:
            index = min(np.searchsorted(curve_times, now), len(curve_times) - 1)
            fill_notional[index] += price / CENTS * amount / SATOSHI
    net = equities - np.cumsum(fill_notional) * fee_bps / 1e4
    edges = net[::BLOCK_SECONDS]
    blocks = np.diff(edges)
    interval = block_interval(blocks)
    inventory = np.array([i for _, _, i in strategy.curve]) / SATOSHI if strategy.curve else np.zeros(1)
    peak = np.maximum.accumulate(np.concatenate([[0.0], net]))[1:]
    volume = strategy.volume
    return {
        "name": strategy.name,
        "grossPnl": gross,
        "fees": fees,
        "netPnl": gross - fees,
        "spreadPnl": strategy.spread_pnl,
        "inventoryPnl": gross - strategy.spread_pnl,
        "volume": volume,
        "fills": len(strategy.fills),
        "breakEvenFeeBps": gross / volume * 1e4 if volume else None,
        "spreadBps": strategy.spread_pnl / volume * 1e4 if volume else None,
        "markouts": markouts,
        "inventoryStd": float(inventory.std()),
        "maxInventory": float(np.abs(inventory).max()),
        "finalInventory": float(inventory[-1]),
        "maxDrawdown": float((peak - net).max()),
        "twoSidedPercent": 100 * strategy.quoted[0] / max(1, strategy.quoted[1]),
        "netPerHour": float(blocks.mean() * 3600 / BLOCK_SECONDS) if len(blocks) else None,
        "netPerHourInterval": [x * 3600 / BLOCK_SECONDS for x in interval] if interval else None,
        "blocks": len(blocks),
        "curve": [
            {"t": t // 1000, "net": round(n, 4), "inventory": round(i / SATOSHI, 6)}
            for (t, _, i), n in thin(list(zip(strategy.curve, net.tolist())))
        ],
    }


def signal_quality(market):
    if len(market.evaluated) < 120:
        return None
    predicted, outcome = np.array(market.evaluated).T
    if predicted.std() == 0 or outcome.std() == 0:
        return None
    # Outcomes overlap, so judge significance on every fifth sample only.
    p, o = predicted[::SIGNAL_HORIZON], outcome[::SIGNAL_HORIZON]
    correlation = float(np.corrcoef(p, o)[0, 1])
    return {
        "horizonSeconds": SIGNAL_HORIZON,
        "correlation": correlation,
        "standardError": 1 / math.sqrt(len(p)),
        "samples": len(p),
    }


def run(hours=6.0, size=0.01, max_inventory=0.05, half_spread_bps=2.0, risk=0.05,
        horizon=60.0, latency_ms=100.0, fee_bps=0.0):
    started = time.time()
    common = (round(size * SATOSHI), round(max_inventory * SATOSHI), int(latency_ms * 1000))
    strategies = [
        Strategy("Avellaneda–Stoikov + flow signal", avellaneda_stoikov(risk, horizon, True), *common, 50),
        Strategy("Avellaneda–Stoikov", avellaneda_stoikov(risk, horizon), *common, 50),
        Strategy("Fixed spread", fixed_spread(half_spread_bps), *common, 50),
        Strategy("Join best bid/ask", join_touch, *common, 1),
    ]
    market, mids, spreads, imbalances, state = replay(hours, strategies)
    traded = [s for s in strategies if s.curve]
    if not traded:
        raise RuntimeError("Not enough recorded data yet: the first ten minutes are warm-up.")
    valid_mids = [(t, m) for t, m in mids if m is not None]
    hour_variance = market.variance or 0.0
    return {
        "generated": int(time.time() * 1000),
        "runtimeSeconds": round(time.time() - started, 1),
        "parameters": {
            "hours": hours, "size": size, "maxInventory": max_inventory,
            "halfSpreadBps": half_spread_bps, "risk": risk, "horizon": horizon,
            "latencyMs": latency_ms, "feeBps": fee_bps,
            "warmupSeconds": WARMUP_SECONDS,
        },
        "data": {
            "from": state["trading_from"] // 1000,
            "to": state["last"] // 1000,
            "hours": sum(1 for _ in strategies[0].curve) * SAMPLE_SECONDS / 3600,
            "events": state["events"],
            "trades": state["trades"],
            "gaps": state["gaps"],
            "marketVolume": state["market_volume"],
            "medianSpreadBps": float(np.median(spreads)),
            "volatilityBpsPerMinute": math.sqrt(hour_variance * 60) / valid_mids[-1][1] * 1e4,
            "fillDecayBps": 1 / market.kappa / valid_mids[-1][1] * 1e4,
        },
        "signal": signal_quality(market),
        "mid": [{"t": t // 1000, "mid": m / CENTS} for t, m in thin(valid_mids)],
        "strategies": [summarize(s, mids, fee_bps) for s in strategies],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name, default in (
        ("hours", 6.0), ("size", 0.01), ("max-inventory", 0.05), ("half-spread-bps", 2.0),
        ("risk", 0.05), ("horizon", 60.0), ("latency-ms", 100.0), ("fee-bps", 0.0),
    ):
        parser.add_argument(f"--{name}", type=float, default=default)
    try:
        json.dump(run(**vars(parser.parse_args())), sys.stdout)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        sys.exit(1)
