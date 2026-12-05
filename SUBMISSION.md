# Problem 3 - Adversarial Market-Making Agent

**Submission Header:** Problem 3 - Adversarial Market-Making Agent
**Candidate Name:** Nitheesha Pamuru
**Institution & Roll Identifier:** VIT-AP | 23BCE20335
**GitHub Repository Link:** https://github.com/nitheesha200506-arch/Yubi-Adversarial-Market-Making-Agent
**Target Commit Hash:** `fe0aae9aec40a0d8552c9522149e3f4b83e73273`

## 1. Problem Definition

Automated market makers earn revenue from the bid-ask spread by providing liquidity. However, they face adverse selection when informed traders, such as latency-advantaged snipers and directional sweepers, execute against outdated quotes before prices adjust.

The objective is to develop an automated market-making agent that manages inventory risk, detects toxic order flow, and dynamically adjusts quotes without accessing hidden or latent fair-value information.

## 2. Solution Approach and Use Case

### User Flow

1. Initialize a price-time-priority LimitOrderBook and competing market makers.
2. At each simulation step, AdversarialMarketMaker observes public market information through observe_market.
3. Calculate EWMA volatility, order-flow imbalance (OFI), a VPIN-inspired toxicity proxy, and realized fill markout.
4. Generate inventory-aware, tick-aligned bid and ask quotes through compute_quotes.
5. Enforce inventory limits and drawdown circuit breakers.
6. Evaluate the agent against NaiveSymmetricMM using PnL, Sharpe ratio, maximum drawdown, markout, and traded volume.

### Design Decision

The solution combines a gated Avellaneda-Stoikov-inspired quoting strategy with OFI and realized markout feedback. This provides interpretable decisions, risk controls, and computationally efficient inference compared with deep reinforcement learning.

## 3. User Interface Design

The project provides a command-line interface (CLI) for running simulations and evaluating trading performance.

The CLI reports:
- Simulation throughput in LOB steps per second.
- Side-by-side ADV_MM and NAIVE_MM performance.
- PnL and annualized Sharpe ratio.
- Maximum drawdown.
- Five-step markout in basis points.
- Traded volume.

The simulation evaluates NORMAL, HIGH_TOXICITY_SNIPER, and FLASH_SWEEP_SHOCK market regimes.

## 4. System Architecture and Technical Approach

### Limit Order Book Engine

- Integer-tick price representation with a tick size of 0.01.
- Price-level dictionaries and collections.deque FIFO order queues.
- Order-ID hash index for order lookup and cancellation.
- Deterministic price-time-priority matching.

### Quoting Strategy

Reservation price:

r = m + drift_OFI - q × gamma × sigma_hat² × tau

Where:
- m = current mid-price.
- q = current inventory.
- gamma = inventory risk-aversion parameter.
- sigma_hat = estimated volatility.
- tau = time horizon.
- drift_OFI = order-flow-based directional adjustment.

Baseline optimal half-spread:

delta* = 0.5 × [gamma × sigma_hat² × tau + (2/gamma) × ln(1 + gamma/kappa)]

The adjusted spread is:

delta_adjusted = delta* × (1 + 1.4 × toxicity)

Additional asymmetric widening is applied to the side exposed to directional order-flow pressure.

The strategy combines an OFI threshold of 0.28 with negative realized markout feedback to estimate potentially toxic market conditions.

## 5. Invariants, Concurrency and Edge Conditions

### Verified Invariants

1. Non-crossed order book: best bid remains strictly below best ask.
2. Self-Trade Prevention: cancel-oldest handling prevents self-trading.
3. Accounting consistency: cash, inventory, and mark-to-market values are maintained consistently.
4. Inventory limits: absolute inventory does not exceed the configured maximum.
5. Drawdown protection: the circuit breaker disables risk-increasing quotes after the configured threshold is reached.

### Adversarial Scenarios

- InformedSniper: simulates informed trading against stale quotes following price jumps.
- ToxicMomentumSweeper: simulates directional multi-step order-book sweeps.

## 6. Empirical Benchmarks and Performance Metrics

### Benchmark Configuration

- Episodes: 4 per market regime.
- Steps per episode: 3,500.
- Market regimes: 3.
- Total LOB steps: 42,000.
- Python version: 3.14.
- NumPy version: 2.5.5.

### Verification Results

- Unit and invariant tests: 5/5 passed.
- Test execution time: 0.556 seconds.

### Container Benchmark Runs

| Metric | Run 1 | Run 2 |
|---|---:|---:|
| Execution time | 10.22 seconds | 8.72 seconds |
| Throughput | 4,110 steps/sec | 4,818 steps/sec |

Trading PnL, Sharpe ratio, maximum drawdown, markout, and volume remained identical across both runs. Execution throughput varied between runs.

### Benchmark Results

| Market Regime | ADV_MM PnL | ADV_MM Sharpe | ADV_MM MaxDD | ADV_MM Markout | NAIVE_MM PnL | NAIVE_MM Sharpe | NAIVE_MM MaxDD |
|---|---:|---:|---:|---:|---:|---:|---:|
| NORMAL | +204.04 | +14.03 | 7.90 | +1.70 bps | +123.17 | +2.73 | 28.48 |
| HIGH_TOXICITY_SNIPER | +201.00 | +13.71 | 5.05 | +1.36 bps | +110.10 | +1.63 | 53.16 |
| FLASH_SWEEP_SHOCK | +219.17 | +14.08 | 7.40 | +1.30 bps | +208.33 | +2.32 | 54.47 |

### Results and Observations

- ADV_MM achieved higher PnL than NAIVE_MM in all three tested market regimes.
- ADV_MM recorded positive five-step markout across all three regimes.
- ADV_MM showed lower maximum drawdown than NAIVE_MM in all three regimes.
- Results were reproducible across both recorded benchmark runs using NumPy 2.5.5.

## 7. Trade-Off Analysis and Scalability Limits

### Design Trade-Offs

- The OFI threshold of 0.28 prevents excessive reactions to minor imbalances but may delay responses to mild directional pressure.
- Integer-tick representation provides exact price arithmetic but reduces flexibility for instruments with different tick sizes.
- The rule-based strategy improves interpretability but may be less adaptive to previously unseen market conditions.

### Scalability Limitations and Improvements

At approximately 10 times the current event rate or when supporting multiple instruments, repeated best-price lookups and cancel-and-replace operations may become bottlenecks.

Potential improvements include:
- Sorted price ladders using C++ or Rust data structures.
- Fenwick trees or suitable heap-based structures for efficient price-level access.
- Incremental order amendment instead of repeated cancellation and replacement.
- Parallel processing for independent instruments and simulation episodes.

## 8. AI Assistance Audit Log (Mandatory)

### Tools Used

- Gemini
- Antigravity
- ChatGPT

### AI-Generated Issue

[Describe one actual incorrect AI-generated suggestion or bug encountered during development.]

### Technical Diagnosis

[Explain how you identified why the suggestion was incorrect through code inspection, debugging, or testing.]

### Correction and Validation

[Describe the correction and the actual test or experiment used to verify it.]

### Final Verification

The project was tested using the documented unit and invariant test suite and benchmark configuration. The recorded results are included in Section 6.