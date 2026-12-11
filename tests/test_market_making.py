"""python -m unittest discover tests"""

import unittest

from backend.market_making import Quote, Strategy
from backend.orderbook import ASK, BID, OrderBook

LOT = 1_000_000


def strategy(max_inventory=5 * LOT):
    return Strategy("test", None, LOT, max_inventory, 100_000, 1)


class BookTest(unittest.TestCase):
    def test_best_price_survives_removals(self):
        book = OrderBook()
        book.set(1, BID, 100, 5)
        book.set(2, BID, 101, 5)
        book.set(3, ASK, 103, 5)
        book.remove(2)
        self.assertEqual((book.best(BID), book.best(ASK)), (100, 103))
        book.set(1, BID, 99, 5)
        self.assertEqual(book.top(BID, 5), [(99, 5)])


class FillTest(unittest.TestCase):
    def quoted(self, ahead=()):
        s = strategy()
        s.quotes[BID] = Quote(100, LOT, frozenset(ahead))
        return s

    def test_orders_ahead_in_queue_trade_first(self):
        s = self.quoted(ahead=[7])
        s.on_trade(0, 100, LOT, 1, 7, 101)
        self.assertEqual(s.inventory, 0)
        s.on_trade(0, 100, LOT, 1, 8, 101)
        self.assertEqual(s.inventory, LOT)

    def test_trade_through_fills_only_traded_size(self):
        s = self.quoted(ahead=[7])
        s.on_trade(0, 99, LOT // 4, 1, 7, 101)
        self.assertEqual(s.inventory, LOT // 4)
        self.assertEqual(s.quotes[BID].remaining, LOT - LOT // 4)

    def test_buyer_aggression_never_fills_our_bid(self):
        s = self.quoted()
        s.on_trade(0, 99, LOT, 0, 8, 101)
        self.assertEqual(s.inventory, 0)

    def test_crossing_resting_order_fills(self):
        s = self.quoted()
        s.on_new_order(0, ASK, 101, LOT, 101)
        self.assertEqual(s.inventory, 0)
        s.on_new_order(0, ASK, 100, LOT, 101)
        self.assertEqual(s.inventory, LOT)

    def test_pnl_splits_into_spread_and_inventory(self):
        s = strategy()
        s.quotes[BID] = Quote(10_000, 100_000_000, frozenset())
        s.fill(0, BID, 100_000_000, 10_100)  # buy 1 BTC at 100 EUR, mid 101
        equity = s.cash + 99  # mid falls to 99
        self.assertAlmostEqual(s.spread_pnl, 1)
        self.assertAlmostEqual(equity - s.spread_pnl, -2)


class QuoteTest(unittest.TestCase):
    def book(self):
        book = OrderBook()
        book.set(1, BID, 100, 5)
        book.set(2, ASK, 110, 5)
        return book

    def test_quote_is_active_only_after_latency(self):
        s, book = strategy(), self.book()
        s.target = lambda *_: (100, 110)
        s.decide(0, 105, None, book)
        s.activate(99_999, book)
        self.assertIsNone(s.quotes[BID])
        s.activate(100_000, book)
        self.assertEqual(s.quotes[BID].ahead, {1})

    def test_post_only_rejects_crossing_quote(self):
        s, book = strategy(), self.book()
        s.pending[BID] = (0, 110)
        s.activate(0, book)
        self.assertIsNone(s.quotes[BID])

    def test_inventory_limit_stops_one_side(self):
        s, book = strategy(LOT), self.book()
        s.inventory = LOT
        s.target = lambda *_: (100, 110)
        s.decide(0, 105, None, book)
        self.assertIsNone(s.pending[BID])
        self.assertIsNotNone(s.pending[ASK])


if __name__ == "__main__":
    unittest.main()
