"""
Deterministic LP dispatch for BESS (intrinsic value calculation).

Formulates the battery dispatch problem as a linear program and solves
with scipy.optimize.linprog. This is the foundation module for computing
the intrinsic value of a battery energy storage system.

LP Formulation
--------------
Decision variables (for T periods):
  p_c[t]  : charging power at time t (MW), t = 0..T-1
  p_d[t]  : discharging power at time t (MW), t = 0..T-1
  s[k][t] : throughput in degradation segment k at time t (MW), k = 0..K-1

Objective (maximize -> negate for linprog which minimizes):
  max  Sigma_t price[t] * (p_d[t] - p_c[t]) * dt - Sigma_t Sigma_k cost[k] * s[k][t] * dt

Subject to:
  SoC[t+1] = SoC[t] + eta_c * p_c[t] * dt - (1/eta_d) * p_d[t] * dt   (energy balance)
  SoC_min <= SoC[t] <= SoC_max                                           (capacity limits)
  0 <= p_c[t] <= P_max                                                    (charge power limit)
  0 <= p_d[t] <= P_max                                                    (discharge power limit)
  p_c[t] + p_d[t] = Sigma_k s[k][t]                                      (throughput = segments)
  0 <= s[k][t] <= segment_width[k] / (T * dt)                            (segment capacity per period)
  SoC[0] = SoC_initial                                                    (initial condition)
  SoC[T] >= SoC_initial (optional: return to initial state)

Note: scipy.linprog MINIMIZES, so we negate the objective.
"""

import numpy as np
from scipy.optimize import linprog

from .battery import Battery, BatteryParams


def solve_deterministic_dispatch(
    battery: Battery,
    prices: np.ndarray,
    dt_hours: float = 1.0,
    soc_initial: float | None = None,
    soc_final_constraint: str = "geq_initial",
    include_degradation: bool = True,
) -> dict:
    """Solve the full-horizon deterministic BESS dispatch LP.

    This computes the intrinsic value: the maximum revenue achievable
    with perfect foresight of the price trajectory.

    Args:
        battery: Battery instance with physical parameters and degradation model
        prices: price vector in EUR/MWh, shape (T,)
        dt_hours: time step duration in hours (default: 1.0)
        soc_initial: initial SoC in MWh (default: from battery params)
        soc_final_constraint: one of:
            - "geq_initial": SoC[T] >= SoC[0] (default, conservative)
            - "free": no terminal constraint
            - "eq_initial": SoC[T] == SoC[0] (strictest)
        include_degradation: whether to include degradation cost (default True)

    Returns:
        dict with:
            p_charge: charging power schedule (MW), shape (T,)
            p_discharge: discharging power schedule (MW), shape (T,)
            soc: state of charge trajectory (MWh), shape (T+1,)
            revenue: gross revenue (EUR) from energy trading
            degradation_cost: total degradation cost (EUR)
            net_profit: revenue - degradation_cost
            throughput_mwh: total energy throughput (charge + discharge) in MWh
            status: solver status string
            solve_time_ms: solver time in milliseconds
    """
    import time as _time

    t_start = _time.perf_counter()

    p = battery.params
    T = len(prices)
    prices = np.asarray(prices, dtype=float)

    # Initial SoC
    soc_init = soc_initial if soc_initial is not None else p.soc_initial_mwh

    # Degradation model
    deg = battery.degradation
    K = deg.n_segments if include_degradation else 0

    # ==========================================================================
    # Decision variables layout:
    #   x = [p_c[0], ..., p_c[T-1], p_d[0], ..., p_d[T-1], s[0][0], ..., s[K-1][T-1]]
    #
    # Indices:
    #   p_c[t] -> index t
    #   p_d[t] -> index T + t
    #   s[k][t] -> index 2*T + k*T + t  (only if include_degradation)
    # ==========================================================================
    n_vars = 2 * T + K * T

    def idx_pc(t):
        return t

    def idx_pd(t):
        return T + t

    def idx_seg(k, t):
        return 2 * T + k * T + t

    # ==========================================================================
    # Objective: maximize revenue - degradation cost
    # linprog minimizes c'x, so we negate.
    #
    # Revenue = Sigma_t price[t] * (p_d[t] - p_c[t]) * dt
    # Degradation = Sigma_t Sigma_k marginal_cost[k] * s[k][t] * dt
    # ==========================================================================
    c = np.zeros(n_vars)
    for t in range(T):
        c[idx_pc(t)] = prices[t] * dt_hours      # cost of charging (negative revenue)
        c[idx_pd(t)] = -prices[t] * dt_hours     # revenue from discharging

    if include_degradation:
        for k in range(K):
            for t in range(T):
                c[idx_seg(k, t)] = deg.segment_marginal_costs[k] * dt_hours

    # ==========================================================================
    # Variable bounds
    # ==========================================================================
    bounds = []
    # p_c[t]: [0, P_max]
    for t in range(T):
        bounds.append((0.0, p.power_capacity_mw))
    # p_d[t]: [0, P_max]
    for t in range(T):
        bounds.append((0.0, p.power_capacity_mw))
    # s[k][t]: [0, segment_width_per_period]
    if include_degradation:
        for k in range(K):
            seg_width = deg.throughput_breakpoints[k + 1] - deg.throughput_breakpoints[k]
            # Total segment capacity over horizon; divide per period
            # Actually: segment is total throughput capacity, not per-period.
            # Each segment variable s[k][t] represents throughput in segment k at time t.
            # Constraint: Sigma_t s[k][t] * dt <= segment_width (total over horizon)
            # Per-period bound: s[k][t] <= P_max * 2 (max possible throughput in one period)
            for t in range(T):
                bounds.append((0.0, 2 * p.power_capacity_mw))

    # ==========================================================================
    # Equality constraints: SoC dynamics
    #
    # SoC[t+1] = SoC[t] + eta_c * p_c[t] * dt - (1/eta_d) * p_d[t] * dt
    #
    # We eliminate SoC variables by expressing SoC[t] in terms of decisions:
    # SoC[t] = SoC[0] + Sigma_{tau=0}^{t-1} (eta_c * p_c[tau] - (1/eta_d) * p_d[tau]) * dt
    #
    # Inequality constraints on SoC become constraints on cumulative sums.
    # ==========================================================================

    # Throughput equality: p_c[t] + p_d[t] = Sigma_k s[k][t] for each t
    # (Only needed if degradation is included)
    A_eq_rows = []
    b_eq_rows = []

    if include_degradation:
        for t in range(T):
            row = np.zeros(n_vars)
            row[idx_pc(t)] = 1.0
            row[idx_pd(t)] = 1.0
            for k in range(K):
                row[idx_seg(k, t)] = -1.0
            A_eq_rows.append(row)
            b_eq_rows.append(0.0)

    # Terminal SoC constraint (equality version)
    if soc_final_constraint == "eq_initial":
        # Sigma_t (eta_c * p_c[t] - (1/eta_d) * p_d[t]) * dt = 0
        row = np.zeros(n_vars)
        for t in range(T):
            row[idx_pc(t)] = p.efficiency_charge * dt_hours
            row[idx_pd(t)] = -(1.0 / p.efficiency_discharge) * dt_hours
        A_eq_rows.append(row)
        b_eq_rows.append(0.0)

    A_eq = np.array(A_eq_rows) if A_eq_rows else None
    b_eq = np.array(b_eq_rows) if b_eq_rows else None

    # ==========================================================================
    # Inequality constraints:
    # 1. SoC upper bound: SoC[t] <= SoC_max  for t=1..T
    # 2. SoC lower bound: SoC[t] >= SoC_min  for t=1..T  (i.e., -SoC[t] <= -SoC_min)
    # 3. Terminal constraint (if geq_initial): SoC[T] >= SoC_initial
    # 4. Total segment throughput: Sigma_t s[k][t] * dt <= segment_width (for each k)
    #
    # SoC[t] = SoC_init + Sigma_{tau=0}^{t-1} (eta_c * p_c[tau] - (1/eta_d) * p_d[tau]) * dt
    # ==========================================================================
    A_ub_rows = []
    b_ub_rows = []

    eta_c = p.efficiency_charge
    eta_d_inv = 1.0 / p.efficiency_discharge

    for t in range(1, T + 1):
        # --- SoC[t] <= SoC_max ---
        # Sigma_{tau=0}^{t-1} (eta_c * p_c[tau] * dt - (1/eta_d) * p_d[tau] * dt) <= SoC_max - SoC_init
        row = np.zeros(n_vars)
        for tau in range(t):
            row[idx_pc(tau)] = eta_c * dt_hours
            row[idx_pd(tau)] = -eta_d_inv * dt_hours
        A_ub_rows.append(row)
        b_ub_rows.append(p.soc_max_mwh - soc_init)

        # --- SoC[t] >= SoC_min  ->  -SoC[t] <= -SoC_min ---
        # -Sigma_{tau=0}^{t-1} (eta_c * p_c[tau] * dt - (1/eta_d) * p_d[tau] * dt) <= SoC_init - SoC_min
        row = np.zeros(n_vars)
        for tau in range(t):
            row[idx_pc(tau)] = -eta_c * dt_hours
            row[idx_pd(tau)] = eta_d_inv * dt_hours
        A_ub_rows.append(row)
        b_ub_rows.append(soc_init - p.soc_min_mwh)

    # Terminal constraint: SoC[T] >= soc_init (conservative: don't deplete)
    if soc_final_constraint == "geq_initial":
        row = np.zeros(n_vars)
        for tau in range(T):
            row[idx_pc(tau)] = -eta_c * dt_hours
            row[idx_pd(tau)] = eta_d_inv * dt_hours
        A_ub_rows.append(row)
        b_ub_rows.append(0.0)  # SoC[T] - SoC_init >= 0 -> -(SoC[T] - SoC_init) <= 0

    # Segment total throughput limits (scaled to horizon length)
    # The degradation segments are defined per-day; scale by number of days in horizon
    if include_degradation:
        n_days = (T * dt_hours) / 24.0
        for k in range(K):
            row = np.zeros(n_vars)
            for t in range(T):
                row[idx_seg(k, t)] = dt_hours
            seg_width = deg.throughput_breakpoints[k + 1] - deg.throughput_breakpoints[k]
            A_ub_rows.append(row)
            b_ub_rows.append(seg_width * n_days)  # scale by days in horizon

    A_ub = np.array(A_ub_rows)
    b_ub = np.array(b_ub_rows)

    # ==========================================================================
    # Solve
    # ==========================================================================
    result = linprog(
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )

    t_end = _time.perf_counter()

    if not result.success:
        return {
            "status": result.message,
            "success": False,
            "p_charge": np.zeros(T),
            "p_discharge": np.zeros(T),
            "soc": np.full(T + 1, soc_init),
            "revenue": 0.0,
            "degradation_cost": 0.0,
            "net_profit": 0.0,
            "throughput_mwh": 0.0,
            "solve_time_ms": (t_end - t_start) * 1000,
        }

    # ==========================================================================
    # Extract solution
    # ==========================================================================
    x = result.x
    p_charge = x[:T]
    p_discharge = x[T:2*T]

    # Reconstruct SoC trajectory
    soc = np.zeros(T + 1)
    soc[0] = soc_init
    for t in range(T):
        soc[t + 1] = soc[t] + eta_c * p_charge[t] * dt_hours - eta_d_inv * p_discharge[t] * dt_hours

    # Revenue (gross, from energy trading)
    revenue = np.sum(prices * (p_discharge - p_charge) * dt_hours)

    # Degradation cost
    if include_degradation:
        seg_vars = x[2*T:].reshape(K, T)
        deg_cost = sum(
            deg.segment_marginal_costs[k] * np.sum(seg_vars[k]) * dt_hours
            for k in range(K)
        )
    else:
        deg_cost = 0.0

    # Total throughput
    throughput = np.sum((p_charge + p_discharge) * dt_hours)

    return {
        "p_charge": p_charge,
        "p_discharge": p_discharge,
        "soc": soc,
        "revenue": revenue,
        "degradation_cost": deg_cost,
        "net_profit": revenue - deg_cost,
        "throughput_mwh": throughput,
        "n_equivalent_cycles": throughput / (2 * p.energy_capacity_mwh),
        "status": "optimal",
        "success": True,
        "solve_time_ms": (t_end - t_start) * 1000,
    }
