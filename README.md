# watt-worth

Intrinsic valuation of a grid-scale battery energy storage system (BESS) using linear programming. Computes the maximum revenue a 1 MW / 2 MWh lithium-ion battery can extract from the German day-ahead electricity market (EPEX Spot) with perfect price foresight.

## What This Does

Given a time series of hourly electricity prices, the LP optimizer finds the profit-maximizing charge/discharge schedule subject to:

- Physical constraints (power limits, state-of-charge bounds, round-trip efficiency losses)
- Degradation costs (piecewise linear approximation of cycle aging, penalizing deep cycling)
- Terminal conditions (battery must end at least as full as it started)

This is the **intrinsic value** — the deterministic lower bound on what the battery is worth. No forecasting, no stochastic modeling, just: "if you knew prices in advance, how much could you earn?"

## Results (2024 German Market)

Using real EPEX Spot day-ahead prices from SMARD.de:

| Metric | Value |
|--------|-------|
| Annual gross revenue | ~45,000 EUR |
| Degradation cost | ~3,500 EUR |
| Net profit | ~41,500 EUR |
| Avg. daily cycles | ~1.2 equivalent |
| Round-trip efficiency | 86.5% |

## Structure

```
src/watt_worth/
├── battery.py        # Physical model: SoC dynamics, degradation (piecewise linear)
├── lp_dispatch.py    # LP formulation and solver (scipy.optimize.linprog + HiGHS)
└── fetch_smard.py    # Fetch day-ahead prices from SMARD.de API

notebooks/
└── 01_bess_intrinsic_value.ipynb   # Full analysis with plots
```

## Quick Start

```bash
git clone https://github.com/timpara/watt-worth-public.git
cd watt-worth-public
pip install -e .

# Fetch price data (2023-2024, takes ~30s)
python -m watt_worth.fetch_smard --start 2023-01-01 --end 2024-12-31

# Run the notebook
jupyter notebook notebooks/01_bess_intrinsic_value.ipynb
```

### Google Colab

```python
!pip install git+https://github.com/timpara/watt-worth-public.git --no-deps
```

All dependencies (numpy, scipy, pandas, matplotlib, requests) are pre-installed in Colab. The notebook fetches price data from the SMARD.de API automatically on first run.

## Requirements

- Python >= 3.10
- numpy, scipy, pandas, matplotlib, requests

## How It Works

**1. Battery model** (`battery.py`): Defines the physical asset — capacity, power limits, efficiency, and a degradation cost model. Degradation uses a convex relaxation: energy throughput is split into segments with increasing marginal cost, approximating the nonlinear relationship between depth-of-discharge and cycle life.

**2. LP dispatch** (`lp_dispatch.py`): Formulates the dispatch problem as a linear program. Decision variables are charge/discharge power at each timestep plus degradation segment allocations. Solved via scipy's HiGHS backend.

**3. Price data** (`fetch_smard.py`): Downloads hourly day-ahead prices from SMARD.de (Bundesnetzagentur). The German market is particularly interesting for storage due to high volatility, solar duck curves, and frequent negative prices.

## Blog Post

Accompanying write-up with full derivation and interpretation:
<!-- TODO: Add link when published -->
[Coming soon]

## License

MIT
