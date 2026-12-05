# Yubi Problem 3 — Adversarial Market-Making Agent

This repository contains the implementation for **Problem 3: Adversarial Market-Making Agent** from the Yubi Engineering Campus Challenge.

## What it does

The project simulates a deterministic price-time-priority limit order book and evaluates an adversarially resilient market-making strategy against a naive symmetric market maker.

Key components:

- `src/orderbook.py` — limit order book, matching, price-time priority, and order-book invariants.
- `src/agents.py` — adversarial and baseline market-making agents, inventory/risk controls, and toxicity-aware quoting.
- `src/tournament.py` — simulation regimes and head-to-head episode evaluation.
- `src/main.py` — command-line benchmark runner.
- `tests/` — automated unit and invariant tests.

## Requirements

- Python 3.11 or newer
- Dependencies pinned in `pyproject.toml` and `requirements.txt`

## Run locally

From this repository directory:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.main --steps 3500 --episodes 4
```

Or run the combined command:

```bash
make test && make run
```

Docker:

```bash
docker build -t yubi-problem-3 .
docker run --rm yubi-problem-3
```

## Benchmark scope

The default benchmark runs 4 episodes of 3,500 steps across three regimes:
`NORMAL`, `HIGH_TOXICITY_SNIPER`, and `FLASH_SWEEP_SHOCK`.

Benchmark output is machine- and environment-dependent. Re-run the command above in the pinned environment before presenting performance numbers as final submission results.

## Before submitting

1. Replace all bracketed candidate/repository placeholders in `SUBMISSION.md`.
2. Confirm the AI-assistance audit log accurately reflects the tools you used.
3. Re-run tests and benchmark in a clean environment with the pinned dependencies.
4. Build and run the Docker image.
5. Push the final repository to GitHub and record the exact commit SHA in `SUBMISSION.md`.
6. Do not modify the submitted commit after the deadline.

