"""Adversarial market-making strategies and opposing order-flow agents."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Deque, List, Optional, Sequence, Tuple
import numpy as np

from src.orderbook import FillEvent, Side


@dataclass
class AgentAccount:
    """Strict double-entry cash, inventory, and markout telemetry per agent."""

    agent_id: str
    initial_cash: float = 1_000_000.0
    cash: Optional[float] = None
    inventory: int = 0
    total_fees: float = 0.0
    total_rebates: float = 0.0
    fills_count: int = 0
    maker_fills: int = 0
    taker_fills: int = 0
    volume_traded: int = 0
    peak_mtm: Optional[float] = None
    max_drawdown: float = 0.0
    mtm_history: List[float] = field(default_factory=list)
    inv_history: List[int] = field(default_factory=list)
    # Track fills for delayed markout toxicity calculation: (fill_ts, side_sign, fill_price, qty)
    pending_markouts: Deque[Tuple[int, int, float, int]] = field(default_factory=deque)
    markout_5_sum: float = 0.0
    markout_5_vol: int = 0

    def __post_init__(self) -> None:
        if self.cash is None:
            self.cash = self.initial_cash
        if self.peak_mtm is None:
            self.peak_mtm = self.initial_cash

    def apply_fill(
        self,
        timestamp: int,
        side: Side,
        price: float,
        qty: int,
        is_maker: bool,
        maker_rebate_bps: float = 0.5,
        taker_fee_bps: float = 1.5,
    ) -> None:
        notional = price * qty
        fee = -notional * (maker_rebate_bps / 10_000.0) if is_maker else notional * (taker_fee_bps / 10_000.0)
        if is_maker:
            self.total_rebates += -fee
            self.maker_fills += 1
        else:
            self.total_fees += fee
            self.taker_fills += 1

        if side == Side.BUY:
            self.inventory += qty
            self.cash -= notional + fee
            sign = 1
        else:
            self.inventory -= qty
            self.cash += notional - fee
            sign = -1

        self.fills_count += 1
        self.volume_traded += qty
        self.pending_markouts.append((timestamp, sign, price, qty))

    def mark_to_market(self, timestamp: int, mid_price: float) -> float:
        mtm = self.cash + self.inventory * mid_price
        self.peak_mtm = max(self.peak_mtm, mtm)
        dd = self.peak_mtm - mtm
        self.max_drawdown = max(self.max_drawdown, dd)
        self.mtm_history.append(mtm)
        self.inv_history.append(self.inventory)

        while self.pending_markouts and (timestamp - self.pending_markouts[0][0]) >= 5:
            _, sign, f_price, qty = self.pending_markouts.popleft()
            self.markout_5_sum += sign * (mid_price - f_price) * qty
            self.markout_5_vol += qty
        return mtm

    @property
    def pnl(self) -> float:
        return (self.mtm_history[-1] if self.mtm_history else self.cash) - self.initial_cash

    @property
    def avg_markout_5_bps(self) -> float:
        if self.markout_5_vol == 0:
            return 0.0
        return (self.markout_5_sum / self.markout_5_vol) * 100.0


@dataclass(frozen=True)
class QuoteInstruction:
    bid_ticks: Optional[int]
    bid_qty: int
    ask_ticks: Optional[int]
    ask_qty: int


class AdversarialMarketMaker:
    """
    Avellaneda-Stoikov inventory-skewed market maker augmented with:
      - Online EWMA volatility tracking
      - Order-Flow Imbalance (OFI) & VPIN-style toxicity detection
      - Realized adverse-selection markout feedback loop
      - Asymmetric toxic-side widening, size throttling, and hard inventory bounds
    """

    def __init__(
        self,
        agent_id: str,
        tick_size: float = 0.01,
        max_inventory: int = 40,
        base_qty: int = 3,
        gamma: float = 0.35,
        kappa: float = 44.0,
        max_drawdown_halt: float = 15_000.0,
    ) -> None:
        self.agent_id = agent_id
        self.tick_size = tick_size
        self.max_inventory = max_inventory
        self.base_qty = base_qty
        self.gamma = gamma
        self.kappa = kappa
        self.max_drawdown_halt = max_drawdown_halt

        self._last_mid: Optional[float] = None
        self._ewma_var: float = (0.04) ** 2
        self._ewma_signed_flow: float = 0.0
        self._ewma_abs_flow: float = 1.0
        self._ewma_markout_bps: float = 0.0
        self._recent_fills: Deque[Tuple[int, int, float]] = deque()
        self.last_toxicity_score: float = 0.0

    def observe_market(
        self,
        timestamp: int,
        mid_price: float,
        recent_trades: Sequence[FillEvent],
    ) -> None:
        """Update online volatility, VPIN/OFI flow imbalance, and realized fill markout."""
        if self._last_mid is not None:
            ret = mid_price - self._last_mid
            self._ewma_var = 0.94 * self._ewma_var + 0.06 * (ret * ret)
        self._last_mid = mid_price

        signed_vol = 0.0
        abs_vol = 0.0
        for tr in recent_trades:
            s = 1.0 if tr.aggressor_side == Side.BUY else -1.0
            signed_vol += s * tr.qty
            abs_vol += tr.qty
            if tr.maker_id == self.agent_id:
                maker_sign = -1 if tr.aggressor_side == Side.BUY else 1
                self._recent_fills.append((timestamp, maker_sign, tr.price))

        self._ewma_signed_flow = 0.85 * self._ewma_signed_flow + 0.15 * signed_vol
        self._ewma_abs_flow = 0.85 * self._ewma_abs_flow + 0.15 * max(0.5, abs_vol)

        # Evaluate short-horizon markout on fills >= 3 steps old
        while self._recent_fills and (timestamp - self._recent_fills[0][0]) >= 3:
            _, m_sign, f_price = self._recent_fills.popleft()
            mo_bps = m_sign * ((mid_price - f_price) / max(1.0, f_price)) * 10_000.0
            self._ewma_markout_bps = 0.82 * self._ewma_markout_bps + 0.18 * mo_bps

    def compute_quotes(
        self,
        mid_price: float,
        inventory: int,
        current_drawdown: float = 0.0,
    ) -> QuoteInstruction:
        """Compute non-crossed, tick-aligned, inventory- and toxicity-adjusted quotes."""
        sigma = max(0.015, math.sqrt(self._ewma_var))
        ofi_ratio = self._ewma_signed_flow / max(1.0, self._ewma_abs_flow)  # in [-1, 1]
        vpin_proxy = abs(ofi_ratio)
        adverse_penalty = max(0.0, -self._ewma_markout_bps) / 4.0
        # Gate toxicity response so normal symmetric noise does not trigger needless widening
        excess_vpin = max(0.0, vpin_proxy - 0.28) / 0.72
        toxicity = min(4.0, 2.5 * excess_vpin + adverse_penalty)
        self.last_toxicity_score = toxicity

        # Avellaneda-Stoikov reservation price + gated OFI drift under toxic bursts
        tau = 1.0
        ofi_sign = 1.0 if ofi_ratio > 0 else -1.0
        ofi_drift = ofi_sign * excess_vpin * 0.50 * max(sigma, self.tick_size * 2.0)
        reservation = mid_price + ofi_drift - inventory * self.gamma * (sigma ** 2) * tau
        base_half_spread = 0.5 * (
            self.gamma * (sigma ** 2) * tau + (2.0 / self.gamma) * math.log(1.0 + self.gamma / self.kappa)
        )
        # Scale spread dynamically with toxicity & volatility
        half_spread = max(self.tick_size * 2.0, base_half_spread * (1.0 + 1.40 * toxicity))

        # Asymmetric adverse-selection skew: widen only the side facing informed sweeps
        ask_toxicity_mult = 1.0 + max(0.0, ofi_ratio - 0.20) * 2.2
        bid_toxicity_mult = 1.0 + max(0.0, -ofi_ratio - 0.20) * 2.2

        raw_bid = reservation - half_spread * bid_toxicity_mult
        raw_ask = reservation + half_spread * ask_toxicity_mult

        bid_ticks = int(math.floor(raw_bid / self.tick_size))
        ask_ticks = int(math.ceil(raw_ask / self.tick_size))
        if bid_ticks >= ask_ticks:
            mid_ticks = int(round(mid_price / self.tick_size))
            bid_ticks = mid_ticks - 1
            ask_ticks = mid_ticks + 1

        # Throttle size as toxicity or inventory concentration rises
        inv_ratio = abs(inventory) / max(1, self.max_inventory)
        size_scale = max(0.25, 1.0 - 0.55 * (toxicity / 4.0) - 0.4 * inv_ratio)
        qty = max(1, int(round(self.base_qty * size_scale)))

        bid_qty = qty if inventory < self.max_inventory else 0
        ask_qty = qty if inventory > -self.max_inventory else 0

        # Drawdown circuit breaker: only allow risk-reducing quotes if drawdown breached
        if current_drawdown >= self.max_drawdown_halt:
            if inventory > 0:
                bid_qty = 0
            elif inventory < 0:
                ask_qty = 0
            else:
                return QuoteInstruction(None, 0, None, 0)

        return QuoteInstruction(
            bid_ticks=bid_ticks if bid_qty > 0 else None,
            bid_qty=bid_qty,
            ask_ticks=ask_ticks if ask_qty > 0 else None,
            ask_qty=ask_qty,
        )


class NaiveSymmetricMM:
    """Fixed-spread baseline market maker with basic position cap (for tournament ablation)."""

    def __init__(
        self,
        agent_id: str,
        tick_size: float = 0.01,
        half_spread_ticks: int = 3,
        max_inventory: int = 40,
        quote_qty: int = 3,
    ) -> None:
        self.agent_id = agent_id
        self.tick_size = tick_size
        self.half_spread_ticks = half_spread_ticks
        self.max_inventory = max_inventory
        self.quote_qty = quote_qty

    def observe_market(
        self, timestamp: int, mid_price: float, recent_trades: Sequence[FillEvent]
    ) -> None:
        pass

    def compute_quotes(
        self, mid_price: float, inventory: int, current_drawdown: float = 0.0
    ) -> QuoteInstruction:
        mid_t = int(round(mid_price / self.tick_size))
        b_t = mid_t - self.half_spread_ticks
        a_t = mid_t + self.half_spread_ticks
        return QuoteInstruction(
            bid_ticks=b_t if inventory < self.max_inventory else None,
            bid_qty=self.quote_qty if inventory < self.max_inventory else 0,
            ask_ticks=a_t if inventory > -self.max_inventory else None,
            ask_qty=self.quote_qty if inventory > -self.max_inventory else 0,
        )
