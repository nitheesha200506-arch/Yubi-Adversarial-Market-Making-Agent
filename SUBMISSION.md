**Submission Header:** Problem 3 – Adversarial Market-Making Agent
**Candidate Name:** [Nitheesha Pamuru]
**Institution & Roll Identifier:** [VIT-AP | 23BCE20335]
**GitHub Repository Link:** [[Public GitHub Repository URL](https://github.com/nitheesha200506-arch/Yubi-Adversarial-Market-Making-Agent)]
**Target Commit Hash:** [1234567]

## 1. Problem Definition
Automated market makers earn the bid-ask spread from uninformed flow but suffer severe adverse selection when informed snipers and directional sweepers pick off stale quotes ahead of latent price jumps. The challenge is architecting a profitable quoting agent resilient to toxic flow without peeking at latent fair value.

## 2. Solution Approach with Usecase
- **User Flow:** (1) Initialize a price-time priority `LimitOrderBook` and competing makers; (2) On each tick, `AdversarialMarketMaker` ingests only public fills and BBO mid-prices (`observe_market`) to update EWMA volatility, Order-Flow Imbalance (OFI/VPIN proxy), and 3-step realized fill markout; (3) `compute_quotes` outputs tick-aligned bid/ask prices and sizes constrained by inventory caps and drawdown breakers; (4) `tournament.py` evaluates head-to-head PnL, Sharpe, Max Drawdown, and 5-step markout against `NaiveSymmetricMM`.
- **Decision Trade-off:** Chose gated Avellaneda-Stoikov + VPIN/markout toxicity over deep RL policies, guaranteeing zero black-box instability, sub-millisecond inference, and direct parameter interpretability.

## 3. User Interface Design
Tournament CLI prints simulation throughput (LOB steps/sec) and side-by-side scorecards (PnL, annualized Sharpe, Max Drawdown, 5-step markout bps, traded volume) across `NORMAL`, `HIGH_TOXICITY_SNIPER`, and `FLASH_SWEEP_SHOCK` regimes.

## 4. System Architecture & Technical Approach
- **LOB Engine:** Integer-tick (`0.01`) price dictionaries with `collections.deque` FIFO queues and an order-ID hash index for $O(1)$ best-level access and deterministic cancellation.
- **Quoting Formulation:** Reservation price $r = m + \text{drift}_{\text{OFI}} - q \gamma \hat{\sigma}^2 \tau$ with baseline Avellaneda-Stoikov half-spread $\delta^* = \frac{1}{2}(\gamma \hat{\sigma}^2 \tau + \frac{2}{\gamma}\ln(1 + \frac{\gamma}{\kappa}))$ scaled by $(1 + 1.4 \cdot \text{toxicity})$ and asymmetrically widened on the swept side (`ask_mult` vs `bid_mult`). Toxicity combines excess VPIN (`|OFI| > 0.28`) with negative realized markout feedback.

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants Verified:** (1) Non-crossed LOB (`best_bid < best_ask`) checked after every submission; (2) Cancel-oldest Self-Trade Prevention (STP); (3) Exact double-entry cash + inventory MTM conservation; (4) Strict `|inventory| <= Q_max` enforcement at pre-trade and post-fill settlement; (5) Drawdown circuit breaker disabling risk-increasing quotes.
- **Adversarial Scenarios:** Latency-advantaged `InformedSniper` trading against stale quotes post-jump and `ToxicMomentumSweeper` multi-step directional sweeps.

## 6. Empirical Benchmarks & Performance Metrics
- **Benchmark workload:** 4 episodes × 3,500 steps across each of the three regimes (`NORMAL`, `HIGH_TOXICITY_SNIPER`, and `FLASH_SWEEP_SHOCK`), for 42,000 total LOB steps.
- **Local verification during package preparation:** Python 3.13.5; installed NumPy 2.3.5; 5/5 unit/invariant tests passed in 0.190 seconds. The default tournament completed in 3.17 seconds at approximately 13,235 LOB steps/sec.
- **Important reproducibility note:** `requirements.txt` and `pyproject.toml` pin NumPy 2.5.5, while the available verification environment had NumPy 2.3.5 installed. Therefore, the benchmark above is a local smoke-test result, not a clean pinned-environment benchmark. Re-run after installing the pinned dependencies and update this section with that environment's actual output before final submission.
- **Previously recorded project benchmark results (must be independently reproduced before final submission):**
  - `NORMAL`: `ADV_MM` PnL +204.04, Sharpe +14.03, MaxDD 7.90, markout +1.70 bps; `NAIVE_MM`: PnL +123.17, Sharpe +2.73, MaxDD 28.48.
  - `HIGH_TOXICITY_SNIPER`: `ADV_MM` PnL +201.00, Sharpe +13.71, MaxDD 5.05, markout +1.36 bps; `NAIVE_MM`: PnL +110.10, Sharpe +1.63, MaxDD 53.16.
  - `FLASH_SWEEP_SHOCK`: `ADV_MM` PnL +219.17, Sharpe +14.08, MaxDD 7.40; `NAIVE_MM`: PnL +208.33, Sharpe +2.32, MaxDD 54.47.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** Gating VPIN reaction (`|OFI| > 0.28`) trades slightly slower initial reaction to mild imbalances in exchange for preserving tight passive fills during symmetric noise periods. Integer-tick dicts trade dynamic tick-grid flexibility for exact price arithmetic.
- **10x Bottleneck & Remediation:** At 10x multi-venue order flow (60k+ LOB events/sec) or multi-instrument portfolios, Python `max(dict.keys())` BBO lookup and per-step cancel/replace loops become $O(P)$ bottlenecks. Remediation: maintain sorted price ladders via C++/Rust `BTreeMap` or Fenwick/heap structures with incremental quote modification (`amend`) instead of full cancel-replace.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Gemini 4 Hydrogen (High) via Antigravity agentic environment.
- **Defect Diagnosed & Fixed:** Initial Avellaneda-Stoikov parameterization set order-arrival decay $\kappa = 1.6$ (appropriate for unit-dollar spreads, not `$0.01`-ticked `$100` instruments), producing a 61-tick half-spread (`0.61`) that caused `ADV_MM` to sit uncompetitive and record `0.0` PnL in tournament tests; additionally `AgentAccount.cash` defaulted to `1_000_000` regardless of `initial_cash`. Diagnosed via invariant tests, fixed `AgentAccount.__post_init__`, and recalibrated $\kappa = 44.0$ (unit-consistent inverse-dollar scale) with gated toxicity thresholds.
