"""End-to-end head-to-head adversarial market-making tournament runner."""

from __future__ import annotations

import argparse
import time
from typing import Dict, List
import numpy as np

from src.agents import AdversarialMarketMaker, NaiveSymmetricMM
from src.tournament import AgentScorecard, MarketRegime, run_tournament_episode


def run_benchmark(steps: int = 3500, episodes: int = 4) -> dict:
    """Run multi-regime head-to-head tournament comparing AdversarialMM vs NaiveSymmetricMM."""
    t0 = time.perf_counter()
    results_by_regime: Dict[str, Dict[str, List[AgentScorecard]]] = {}

    regimes = [
        MarketRegime.NORMAL,
        MarketRegime.HIGH_TOXICITY_SNIPER,
        MarketRegime.FLASH_SWEEP_SHOCK,
    ]
    for r_idx, regime in enumerate(regimes):
        adv_cards: List[AgentScorecard] = []
        naive_cards: List[AgentScorecard] = []
        for ep in range(episodes):
            seed = 1000 + r_idx * 100 + ep
            adv = AdversarialMarketMaker("ADV_MM", max_inventory=40, base_qty=3)
            naive = NaiveSymmetricMM("NAIVE_MM", half_spread_ticks=3, max_inventory=40, quote_qty=3)
            cards = run_tournament_episode([adv, naive], regime=regime, n_steps=steps, seed=seed)
            adv_cards.append(cards["ADV_MM"])
            naive_cards.append(cards["NAIVE_MM"])
        results_by_regime[regime.value] = {"ADV_MM": adv_cards, "NAIVE_MM": naive_cards}

    elapsed = time.perf_counter() - t0
    total_steps = len(regimes) * episodes * steps
    return {
        "elapsed_s": elapsed,
        "steps_per_sec": total_steps / max(1e-9, elapsed),
        "regimes": results_by_regime,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Yubi Problem 3: Adversarial Market-Making Tournament")
    parser.add_argument("--steps", type=int, default=3500)
    parser.add_argument("--episodes", type=int, default=4)
    args = parser.parse_args()

    res = run_benchmark(steps=args.steps, episodes=args.episodes)
    print("=" * 78)
    print("YUBI PROBLEM 3: ADVERSARIAL MARKET-MAKING AGENT (BONUS TRACK TOURNAMENT)")
    print("=" * 78)
    print(f"Simulation Speed: {res['steps_per_sec']:,.0f} LOB steps/sec (Elapsed: {res['elapsed_s']:.2f}s)")
    print("-" * 78)
    for regime_name, agents in res["regimes"].items():
        print(f"Regime: {regime_name}")
        for agent_id, cards in agents.items():
            mean_pnl = float(np.mean([c.pnl for c in cards]))
            mean_sharpe = float(np.mean([c.sharpe for c in cards]))
            mean_dd = float(np.mean([c.max_drawdown for c in cards]))
            mean_mo = float(np.mean([c.avg_markout_5_bps for c in cards]))
            mean_vol = float(np.mean([c.volume_traded for c in cards]))
            print(
                f"  {agent_id:<10s} | PnL={mean_pnl:+8.2f} | Sharpe={mean_sharpe:+5.2f} | "
                f"MaxDD={mean_dd:6.2f} | 5-Step Markout={mean_mo:+6.2f}bps | Vol={mean_vol:6.0f}"
            )
    print("=" * 78)


if __name__ == "__main__":
    main()
