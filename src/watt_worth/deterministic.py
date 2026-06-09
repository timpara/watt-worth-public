"""
Deterministic multi-period dispatch (intrinsic value calculation).

Wraps lp_dispatch to solve the full-horizon deterministic problem.
This serves as the baseline against which stochastic value is measured.

Provides:
- intrinsic_value(): full-horizon perfect foresight optimization
- weekly_intrinsic_value(): sum of weekly optimizations (more practical)
"""

import numpy as np
from .battery import Battery
from .lp_dispatch import solve_deterministic_dispatch


def intrinsic_value(
    battery: Battery,
    forward_curve: np.ndarray,
    include_degradation: bool = True,
) -> dict:
    """Compute intrinsic value: optimal dispatch against known forward curve.

    This is the lower bound on battery value — assumes perfect foresight
    but represents the value locked in by a deterministic hedging strategy.

    Args:
        battery: Battery instance
        forward_curve: hourly prices (EUR/MWh), shape (T,)
        include_degradation: whether to include degradation cost

    Returns:
        dict with dispatch results (see solve_deterministic_dispatch)
    """
    return solve_deterministic_dispatch(
        battery, forward_curve, include_degradation=include_degradation
    )


def weekly_intrinsic_value(
    battery: Battery,
    prices: np.ndarray,
    include_degradation: bool = True,
) -> dict:
    """Compute intrinsic value by optimizing each week independently.

    More practical than full-horizon LP for long time series.
    Assumes SoC returns to initial at end of each week (conservative).

    Args:
        battery: Battery instance
        prices: hourly prices (EUR/MWh), shape (T,) where T is multiple of 168

    Returns:
        dict with aggregated results across all weeks:
            total_revenue, total_degradation_cost, total_net_profit,
            total_throughput_mwh, total_equivalent_cycles,
            weekly_profits (list), total_solve_time_ms
    """
    T = len(prices)
    week_hours = 168

    total_revenue = 0.0
    total_deg_cost = 0.0
    total_throughput = 0.0
    total_solve_time = 0.0
    weekly_profits = []

    # Process full weeks
    n_full_weeks = T // week_hours
    remainder = T % week_hours

    for w in range(n_full_weeks):
        week_prices = prices[w * week_hours: (w + 1) * week_hours]
        result = solve_deterministic_dispatch(
            battery, week_prices, include_degradation=include_degradation
        )
        total_revenue += result["revenue"]
        total_deg_cost += result["degradation_cost"]
        total_throughput += result["throughput_mwh"]
        total_solve_time += result["solve_time_ms"]
        weekly_profits.append(result["net_profit"])

    # Process remainder (partial week)
    if remainder > 0:
        rem_prices = prices[n_full_weeks * week_hours:]
        result = solve_deterministic_dispatch(
            battery, rem_prices, include_degradation=include_degradation
        )
        total_revenue += result["revenue"]
        total_deg_cost += result["degradation_cost"]
        total_throughput += result["throughput_mwh"]
        total_solve_time += result["solve_time_ms"]
        weekly_profits.append(result["net_profit"])

    n_days = T / 24.0
    return {
        "total_revenue": total_revenue,
        "total_degradation_cost": total_deg_cost,
        "total_net_profit": total_revenue - total_deg_cost,
        "total_throughput_mwh": total_throughput,
        "total_equivalent_cycles": total_throughput / (2 * battery.params.energy_capacity_mwh),
        "avg_cycles_per_day": total_throughput / (2 * battery.params.energy_capacity_mwh) / n_days,
        "avg_daily_profit": (total_revenue - total_deg_cost) / n_days,
        "weekly_profits": weekly_profits,
        "total_solve_time_ms": total_solve_time,
        "n_weeks": len(weekly_profits),
    }
