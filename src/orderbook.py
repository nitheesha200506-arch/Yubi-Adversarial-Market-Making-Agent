"""Price-time priority Limit Order Book with integer-tick determinism and self-trade prevention."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict, List, Optional, Tuple


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass
class Order:
    order_id: int
    agent_id: str
    side: Side
    price_ticks: int
    qty: int
    timestamp: int


@dataclass(frozen=True)
class FillEvent:
    timestamp: int
    price_ticks: int
    price: float
    qty: int
    aggressor_id: str
    aggressor_side: Side
    maker_id: str
    maker_order_id: int


class LimitOrderBook:
    """Deterministic continuous double-auction LOB with price-time priority and STP."""

    def __init__(self, tick_size: float = 0.01) -> None:
        if tick_size <= 0:
            raise ValueError("tick_size must be positive.")
        self.tick_size = tick_size
        self._next_order_id = 1
        self.bids: Dict[int, Deque[Order]] = {}
        self.asks: Dict[int, Deque[Order]] = {}
        self._order_index: Dict[int, Order] = {}
        self._agent_orders: Dict[str, List[int]] = {}

    def to_ticks(self, price: float) -> int:
        return int(round(price / self.tick_size))

    def to_price(self, ticks: int) -> float:
        return round(ticks * self.tick_size, 8)

    def best_bid_ticks(self) -> Optional[int]:
        return max(self.bids.keys()) if self.bids else None

    def best_ask_ticks(self) -> Optional[int]:
        return min(self.asks.keys()) if self.asks else None

    def mid_price(self, fallback: float = 100.0) -> float:
        bb, ba = self.best_bid_ticks(), self.best_ask_ticks()
        if bb is not None and ba is not None:
            return self.to_price_float(0.5 * (bb + ba))
        if bb is not None:
            return self.to_price(bb)
        if ba is not None:
            return self.to_price(ba)
        return fallback

    def to_price_float(self, ticks_float: float) -> float:
        return round(ticks_float * self.tick_size, 8)

    def spread_ticks(self) -> Optional[int]:
        bb, ba = self.best_bid_ticks(), self.best_ask_ticks()
        if bb is None or ba is None:
            return None
        return ba - bb

    def assert_invariants(self) -> None:
        """Verify strict non-crossed book invariant."""
        bb, ba = self.best_bid_ticks(), self.best_ask_ticks()
        if bb is not None and ba is not None and bb >= ba:
            raise AssertionError(f"Crossed book invariant violated: bid={bb} >= ask={ba}")

    def cancel_agent_orders(self, agent_id: str) -> int:
        """Cancel all resting orders belonging to agent_id."""
        oids = self._agent_orders.pop(agent_id, [])
        cancelled = 0
        for oid in oids:
            order = self._order_index.pop(oid, None)
            if order is None:
                continue
            book = self.bids if order.side == Side.BUY else self.asks
            q = book.get(order.price_ticks)
            if q is not None:
                try:
                    q.remove(order)
                    cancelled += 1
                except ValueError:
                    pass
                if not q:
                    del book[order.price_ticks]
        return cancelled

    def _add_resting(self, order: Order) -> None:
        book = self.bids if order.side == Side.BUY else self.asks
        if order.price_ticks not in book:
            book[order.price_ticks] = deque()
        book[order.price_ticks].append(order)
        self._order_index[order.order_id] = order
        self._agent_orders.setdefault(order.agent_id, []).append(order.order_id)

    def submit_limit(
        self,
        agent_id: str,
        side: Side,
        price_ticks: int,
        qty: int,
        timestamp: int,
    ) -> Tuple[Optional[int], List[FillEvent]]:
        """Submit limit order with aggressive matching and cancel-oldest self-trade prevention."""
        if qty <= 0:
            return None, []

        fills: List[FillEvent] = []
        rem_qty = qty
        opp_book = self.asks if side == Side.BUY else self.bids

        while rem_qty > 0 and opp_book:
            best_opp = min(opp_book.keys()) if side == Side.BUY else max(opp_book.keys())
            crosses = (price_ticks >= best_opp) if side == Side.BUY else (price_ticks <= best_opp)
            if not crosses:
                break

            level_q = opp_book[best_opp]
            while rem_qty > 0 and level_q:
                maker = level_q[0]
                if maker.agent_id == agent_id:
                    # Self-trade prevention: cancel resting self order rather than matching
                    level_q.popleft()
                    self._order_index.pop(maker.order_id, None)
                    continue

                traded = min(rem_qty, maker.qty)
                rem_qty -= traded
                maker.qty -= traded
                fills.append(
                    FillEvent(
                        timestamp=timestamp,
                        price_ticks=best_opp,
                        price=self.to_price(best_opp),
                        qty=traded,
                        aggressor_id=agent_id,
                        aggressor_side=side,
                        maker_id=maker.agent_id,
                        maker_order_id=maker.order_id,
                    )
                )
                if maker.qty == 0:
                    level_q.popleft()
                    self._order_index.pop(maker.order_id, None)

            if not level_q:
                del opp_book[best_opp]

        resting_id: Optional[int] = None
        if rem_qty > 0:
            resting_id = self._next_order_id
            self._next_order_id += 1
            self._add_resting(
                Order(
                    order_id=resting_id,
                    agent_id=agent_id,
                    side=side,
                    price_ticks=price_ticks,
                    qty=rem_qty,
                    timestamp=timestamp,
                )
            )
        self.assert_invariants()
        return resting_id, fills

    def submit_market(
        self,
        agent_id: str,
        side: Side,
        qty: int,
        timestamp: int,
    ) -> List[FillEvent]:
        """Execute aggressive market order up to available opposite-side liquidity."""
        if qty <= 0:
            return []
        extreme_ticks = 10_000_000 if side == Side.BUY else -10_000_000
        _, fills = self.submit_limit(agent_id, side, extreme_ticks, qty, timestamp)
        # Market order does not rest on book if liquidity exhausted
        self.cancel_agent_orders(agent_id) if False else None
        # Ensure any unfilled residual at extreme_ticks is stripped cleanly
        opp_side_book = self.bids if side == Side.BUY else self.asks
        if extreme_ticks in opp_side_book:
            q = opp_side_book.pop(extreme_ticks)
            for ord_obj in q:
                self._order_index.pop(ord_obj.order_id, None)
        return fills
