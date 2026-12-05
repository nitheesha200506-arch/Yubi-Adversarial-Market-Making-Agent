"""Unit, microstructure invariant, and adversarial resilience tests for Problem 3."""

from __future__ import annotations

import unittest

from src.agents import AdversarialMarketMaker, AgentAccount, NaiveSymmetricMM
from src.orderbook import LimitOrderBook, Side
from src.tournament import MarketRegime, run_tournament_episode


class TestOrderBookAndInvariants(unittest.TestCase):
    def test_price_time_priority_and_non_crossed_invariant(self) -> None:
        lob = LimitOrderBook(tick_size=0.01)
        lob.submit_limit("M1", Side.SELL, 10005, 5, timestamp=1)
        lob.submit_limit("M2", Side.SELL, 10005, 5, timestamp=2)
        lob.submit_limit("M3", Side.BUY, 10000, 5, timestamp=3)
        lob.assert_invariants()

        fills = lob.submit_market("TAKER", Side.BUY, 6, timestamp=4)
        self.assertEqual(len(fills), 2)
        self.assertEqual(fills[0].maker_id, "M1")
        self.assertEqual(fills[0].qty, 5)
        self.assertEqual(fills[1].maker_id, "M2")
        self.assertEqual(fills[1].qty, 1)
        lob.assert_invariants()

    def test_self_trade_prevention(self) -> None:
        lob = LimitOrderBook(tick_size=0.01)
        lob.submit_limit("MM_A", Side.SELL, 10002, 4, timestamp=1)
        # Same agent attempts aggressive buy crossing its own ask -> cancelled instead of self-fill
        _, fills = lob.submit_limit("MM_A", Side.BUY, 10005, 4, timestamp=2)
        self.assertEqual(len(fills), 0)
        self.assertIsNone(lob.best_ask_ticks())

    def test_accounting_conservation(self) -> None:
        acc = AgentAccount("TEST", initial_cash=100_000.0)
        acc.apply_fill(1, Side.BUY, 100.00, 10, is_maker=True, maker_rebate_bps=0.0)
        acc.apply_fill(2, Side.SELL, 100.50, 10, is_maker=True, maker_rebate_bps=0.0)
        mtm = acc.mark_to_market(3, 101.00)
        self.assertEqual(acc.inventory, 0)
        self.assertAlmostEqual(mtm - acc.initial_cash, 5.0, places=9)

    def test_toxicity_detector_widens_quotes_under_adverse_flow(self) -> None:
        mm = AdversarialMarketMaker("ADV", tick_size=0.01)
        q_calm = mm.compute_quotes(100.00, inventory=0)
        spread_calm = (q_calm.ask_ticks - q_calm.bid_ticks)

        # Inject repeated toxic buy sweeps + negative maker markout
        from src.orderbook import FillEvent

        for step in range(1, 12):
            f = FillEvent(
                timestamp=step,
                price_ticks=10000 + step * 3,
                price=100.00 + step * 0.03,
                qty=10,
                aggressor_id="SNIPER",
                aggressor_side=Side.BUY,
                maker_id="ADV",
                maker_order_id=step,
            )
            mm.observe_market(step, 100.00 + step * 0.05, [f])
        q_toxic = mm.compute_quotes(100.55, inventory=0)
        spread_toxic = (q_toxic.ask_ticks - q_toxic.bid_ticks)
        self.assertGreater(spread_toxic, spread_calm)

    def test_adversarial_mm_outperforms_naive_under_toxic_sniper_regime(self) -> None:
        adv = AdversarialMarketMaker("ADV_MM", max_inventory=35, base_qty=3)
        naive = NaiveSymmetricMM("NAIVE_MM", half_spread_ticks=3, max_inventory=35, quote_qty=3)
        cards = run_tournament_episode(
            [adv, naive],
            regime=MarketRegime.HIGH_TOXICITY_SNIPER,
            n_steps=2500,
            seed=777,
        )
        self.assertLessEqual(abs(cards["ADV_MM"].final_inventory), 35)
        self.assertGreater(cards["ADV_MM"].pnl, 0.0)
        self.assertGreater(cards["ADV_MM"].sharpe, cards["NAIVE_MM"].sharpe)
        self.assertLess(cards["ADV_MM"].max_drawdown, cards["NAIVE_MM"].max_drawdown)


if __name__ == "__main__":
    unittest.main()
