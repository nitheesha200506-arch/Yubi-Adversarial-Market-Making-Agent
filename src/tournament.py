"""Adversarial multi-agent LOB simulator and head-to-head market-making tournament."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Dict, List, Protocol, Sequence, Tuple
import numpy as np

from src.agents import AdversarialMarketMaker, AgentAccount, NaiveSymmetricMM, QuoteInstruction
from src.orderbook import FillEvent, LimitOrderBook, Side


class MarketRegime(str, Enum):
    NORMAL = "NORMAL"
    HIGH_TOXICITY_SNIPER = "HIGH_TOXICITY_SNIPER"
    FLASH_SWEEP_SHOCK = "FLASH_SWEEP_SHOCK"


class MarketMakerProtocol(Protocol):
    agent_id: str
    max_inventory: int

    def observe_market(
        self, timestamp: int, mid_price: float, recent_trades: Sequence[FillEvent]
    ) -> None: ...

    def compute_quotes(
        self, mid_price: float, inventory: int, current_drawdown: float = 0.0
    ) -> QuoteInstruction: ...


@dataclass(frozen=True)
class AgentScorecard:
    agent_id: str
    pnl: float
    sharpe: float
    max_drawdown: float
    fills_count: int
    volume_traded: int
    final_inventory: int
    inv_std: float
    avg_markout_5_bps: float
    rebates_minus_fees: float


def _compute_sharpe(mtm_series: Sequence[float]) -> float:
    if len(mtm_series) < 5:
        return 0.0
    diffs = np.diff(np.asarray(mtm_series, dtype=np.float64))
    std = float(np.std(diffs))
    if std < 1e-12:
        return 0.0
    return float(np.mean(diffs) / std * math.sqrt(252.0 * 20.0))


def run_tournament_episode(
    makers: Sequence[MarketMakerProtocol],
    regime: MarketRegime = MarketRegime.HIGH_TOXICITY_SNIPER,
    n_steps: int = 3000,
    seed: int = 42,
    tick_size: float = 0.01,
) -> Dict[str, AgentScorecard]:
    """
    Execute a live continuous double-auction episode with competing market makers
    against NoiseTraders, InformedSnipers, and ToxicMomentumSweepers.
    """
    rng = np.random.default_rng(seed)
    lob = LimitOrderBook(tick_size=tick_size)
    accounts: Dict[str, AgentAccount] = {m.agent_id: AgentAccount(m.agent_id) for m in makers}
    # Separate clearing accounts for opposing flow agents
    flow_accounts: Dict[str, AgentAccount] = {
        "NOISE": AgentAccount("NOISE"),
        "SNIPER": AgentAccount("SNIPER"),
        "SWEEPER": AgentAccount("SWEEPER"),
        "ANCHOR": AgentAccount("ANCHOR"),
    }

    fair_value = 100.00
    last_mid = 100.00
    recent_fills: List[FillEvent] = []

    if regime == MarketRegime.NORMAL:
        jump_prob, jump_std, sniper_rate, sweep_prob = 0.015, 0.08, 0.12, 0.01
    elif regime == MarketRegime.HIGH_TOXICITY_SNIPER:
        jump_prob, jump_std, sniper_rate, sweep_prob = 0.045, 0.16, 0.45, 0.03
    else:  # FLASH_SWEEP_SHOCK
        jump_prob, jump_std, sniper_rate, sweep_prob = 0.06, 0.20, 0.50, 0.08

    active_sweep_dir = Side.BUY
    active_sweep_rem = 0

    for t in range(1, n_steps + 1):
        # 1. Latent fundamental evolution (diffusion + informed jumps)
        fair_value += float(rng.normal(0.0, 0.02))
        if rng.random() < jump_prob:
            fair_value += float(rng.choice([-1.0, 1.0]) * abs(rng.normal(jump_std, jump_std * 0.4)))
        fair_value = max(20.0, fair_value)

        # Maintain thin background anchor liquidity far from fair value to prevent empty-book lockup
        lob.cancel_agent_orders("ANCHOR")
        fv_ticks = lob.to_ticks(fair_value)
        lob.submit_limit("ANCHOR", Side.BUY, fv_ticks - 18, 20, t)
        lob.submit_limit("ANCHOR", Side.SELL, fv_ticks + 18, 20, t)

        # 2. Makers observe public market (never latent fair_value!) and refresh post-only quotes
        obs_mid = lob.mid_price(fallback=last_mid)
        for maker in makers:
            maker.observe_market(t, obs_mid, recent_fills)
            lob.cancel_agent_orders(maker.agent_id)
            acc = accounts[maker.agent_id]
            dd = acc.peak_mtm - (acc.cash + acc.inventory * obs_mid)
            q = maker.compute_quotes(obs_mid, acc.inventory, current_drawdown=max(0.0, dd))

            # Post-only clamping avoids accidental cross-taking against resting quotes
            cur_ba = lob.best_ask_ticks()
            cur_bb = lob.best_bid_ticks()
            if q.bid_ticks is not None and q.bid_qty > 0:
                b_ticks = q.bid_ticks if cur_ba is None else min(q.bid_ticks, cur_ba - 1)
                if acc.inventory + q.bid_qty <= maker.max_inventory:
                    lob.submit_limit(maker.agent_id, Side.BUY, b_ticks, q.bid_qty, t)
            if q.ask_ticks is not None and q.ask_qty > 0:
                a_ticks = q.ask_ticks if cur_bb is None else max(q.ask_ticks, cur_bb + 1)
                if acc.inventory - q.ask_qty >= -maker.max_inventory:
                    lob.submit_limit(maker.agent_id, Side.SELL, a_ticks, q.ask_qty, t)

        # 3. Opposing order arrivals for this step
        step_fills: List[FillEvent] = []

        # (a) Informed Sniper checks if resting quotes are mispriced relative to latent fair_value
        if rng.random() < sniper_rate:
            ba = lob.best_ask_ticks()
            bb = lob.best_bid_ticks()
            edge = 0.025
            if ba is not None and fair_value > lob.to_price(ba) + edge:
                step_fills.extend(lob.submit_market("SNIPER", Side.BUY, int(rng.integers(2, 6)), t))
            elif bb is not None and fair_value < lob.to_price(bb) - edge:
                step_fills.extend(lob.submit_market("SNIPER", Side.SELL, int(rng.integers(2, 6)), t))

        # (b) Toxic Momentum Sweeper bursts
        if active_sweep_rem == 0 and rng.random() < sweep_prob:
            active_sweep_dir = Side.BUY if rng.random() < 0.5 else Side.SELL
            active_sweep_rem = int(rng.integers(4, 10))
        if active_sweep_rem > 0:
            step_fills.extend(lob.submit_market("SWEEPER", active_sweep_dir, int(rng.integers(2, 5)), t))
            active_sweep_rem -= 1

        # (c) Uninformed Noise Traders
        n_noise = int(rng.integers(1, 4))
        for _ in range(n_noise):
            n_side = Side.BUY if rng.random() < 0.5 else Side.SELL
            n_qty = int(rng.integers(1, 4))
            step_fills.extend(lob.submit_market("NOISE", n_side, n_qty, t))

        # 4. Settle all fills and verify strict inventory bounds
        for fl in step_fills:
            agg_acc = accounts.get(fl.aggressor_id) or flow_accounts[fl.aggressor_id]
            mak_acc = accounts.get(fl.maker_id) or flow_accounts[fl.maker_id]
            maker_side = Side.SELL if fl.aggressor_side == Side.BUY else Side.BUY
            agg_acc.apply_fill(t, fl.aggressor_side, fl.price, fl.qty, is_maker=False)
            mak_acc.apply_fill(t, maker_side, fl.price, fl.qty, is_maker=True)

        recent_fills = step_fills
        last_mid = lob.mid_price(fallback=last_mid)
        for maker in makers:
            acc = accounts[maker.agent_id]
            if abs(acc.inventory) > maker.max_inventory:
                raise AssertionError(
                    f"Inventory invariant breached by {maker.agent_id}: {acc.inventory}"
                )
            acc.mark_to_market(t, last_mid)

    scorecards: Dict[str, AgentScorecard] = {}
    for maker in makers:
        acc = accounts[maker.agent_id]
        scorecards[maker.agent_id] = AgentScorecard(
            agent_id=maker.agent_id,
            pnl=acc.pnl,
            sharpe=_compute_sharpe(acc.mtm_history),
            max_drawdown=acc.max_drawdown,
            fills_count=acc.fills_count,
            volume_traded=acc.volume_traded,
            final_inventory=acc.inventory,
            inv_std=float(np.std(acc.inv_history)) if acc.inv_history else 0.0,
            avg_markout_5_bps=acc.avg_markout_5_bps,
            rebates_minus_fees=acc.total_rebates - acc.total_fees,
        )
    return scorecards
