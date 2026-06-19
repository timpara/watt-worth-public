"""
Dynamic programming via backward induction on discretized state space.

Implements the Bellman recursion:
  V_t(soc) = max_a { reward(soc, a, price_t) + V_{t+1}(soc') }

where:
  soc' = soc + eta_c * max(a, 0) * dt - (1/eta_d) * max(-a, 0) * dt
  reward = price_t * (-a) * dt - degradation_cost(|a|)
  a > 0 means charging (buying from grid), a < 0 means discharging (selling)

Convention: action a = net power FROM grid perspective
  a > 0: charging (consuming from grid, paying price)
  a < 0: discharging (injecting to grid, earning price)

Purpose:
- Verify equivalence with LP solution (deterministic case)
- Visualize value functions V_t(SoC) — key pedagogical tool
- Demonstrate curse of dimensionality (motivates SDDP)
- Bridge concept: SDDP approximates V_t with linear cuts instead of grid
"""

import time as _time
from dataclasses import dataclass

import numpy as np

from .battery import Battery


@dataclass
class DPResult:
    """Results from backward induction DP."""

    value_functions: np.ndarray  # shape (T+1, n_soc) — V_t(soc_i)
    optimal_actions: np.ndarray  # shape (T, n_soc) — best action at (t, soc_i)
    total_value: float  # V_0(soc_initial)
    soc_grid: np.ndarray  # the SoC grid used
    # Forward simulation results (after calling simulate)
    soc_trajectory: np.ndarray | None = None
    action_trajectory: np.ndarray | None = None
    profit_trajectory: np.ndarray | None = None
    solve_time_ms: float = 0.0


class DPSolver:
    """Backward induction DP solver on discretized state space.

    Solves the deterministic BESS dispatch by discretizing the SoC state
    and applying Bellman's equation backward in time.

    The key insight for the blog: the value function V_t(SoC) tells you
    "what is it worth to have SoC megawatt-hours stored at time t?"
    This is exactly what SDDP will later approximate with linear cuts.
    """

    def __init__(
        self,
        battery: Battery,
        n_soc_points: int = 101,
        n_action_points: int = 41,
    ):
        """
        Args:
            battery: Battery instance with physical parameters
            n_soc_points: number of discretization points for SoC state
            n_action_points: number of discretization points for action space
        """
        self.battery = battery
        self.n_soc = n_soc_points
        self.n_actions = n_action_points

        p = battery.params
        self.soc_grid = np.linspace(p.soc_min_mwh, p.soc_max_mwh, n_soc_points)
        self.soc_step = self.soc_grid[1] - self.soc_grid[0]

        # Action grid: net power from grid (positive = charging, negative = discharging)
        # Range: [-P_max (full discharge), +P_max (full charge)]
        self.action_grid = np.linspace(
            -p.power_capacity_mw, p.power_capacity_mw, n_action_points
        )

    def _soc_transition(self, soc: float, action: float, dt: float) -> float:
        """Compute next SoC given current SoC and action.

        Args:
            soc: current state of charge (MWh)
            action: net power from grid (MW). Positive=charge, negative=discharge.
            dt: time step (hours)

        Returns:
            Next SoC (MWh). Returns np.nan if infeasible.
        """
        p = self.battery.params

        if action >= 0:
            # Charging: energy stored = action * eta_c * dt
            soc_next = soc + action * p.efficiency_charge * dt
        else:
            # Discharging: energy removed = |action| / eta_d * dt
            soc_next = soc + action * (1.0 / p.efficiency_discharge) * dt

        # Check feasibility
        if soc_next < p.soc_min_mwh - 1e-9 or soc_next > p.soc_max_mwh + 1e-9:
            return np.nan

        return np.clip(soc_next, p.soc_min_mwh, p.soc_max_mwh)

    def _stage_reward(self, action: float, price: float, dt: float) -> float:
        """Compute immediate reward for an action at a given price.

        Revenue from discharging minus cost of charging, minus degradation.

        Args:
            action: net power from grid (MW). Positive=charge, negative=discharge.
            price: electricity price (EUR/MWh)
            dt: time step (hours)

        Returns:
            Stage reward in EUR
        """
        # Revenue: selling (action < 0) earns money, buying (action > 0) costs money
        revenue = -action * price * dt

        # Degradation cost: based on throughput = |action| * dt
        throughput = abs(action) * dt
        deg_cost = self.battery.degradation.cost_for_throughput(throughput)

        return revenue - deg_cost

    def solve(
        self,
        prices: np.ndarray,
        dt_hours: float = 1.0,
        terminal_value: np.ndarray | None = None,
        require_terminal_soc: bool = False,
        degradation_rate: float | None = None,
    ) -> DPResult:
        """Run backward induction for a deterministic price sequence.

        Bellman equation:
          V_t(soc) = max_a { reward(soc, a, price_t) + V_{t+1}(transition(soc, a)) }

        Args:
            prices: hourly prices, shape (T,)
            dt_hours: time step in hours (default 1.0)
            terminal_value: V_T(soc) for each grid point. Default: zeros.
                If require_terminal_soc=True, this is overridden.
            require_terminal_soc: if True, set V_T = -inf for SoC < initial
                (mimics the LP terminal constraint SoC[T] >= SoC[0])
            degradation_rate: if provided, use a flat EUR/MWh cost instead of
                the piecewise model. Set to 0.0 for no degradation.

        Returns:
            DPResult with value functions, optimal policy, and total value
        """
        t_start = _time.perf_counter()

        T = len(prices)
        n_soc = self.n_soc
        n_act = self.n_actions

        # Value function storage: V[t, i] = value at time t, SoC grid point i
        V = np.zeros((T + 1, n_soc))

        # Terminal value
        if require_terminal_soc:
            # Hard constraint: SoC[T] must be >= initial SoC
            soc_init = self.battery.params.soc_initial_mwh
            for i, soc in enumerate(self.soc_grid):
                if soc < soc_init - 1e-6:
                    V[T, i] = -1e8  # infeasible: effectively prohibits ending below initial
                else:
                    V[T, i] = 0.0
        elif terminal_value is not None:
            V[T, :] = terminal_value

        # Optimal action storage: action[t, i] = best action at time t, state i
        opt_action = np.zeros((T, n_soc))

        # Precompute: for each (soc_i, action_j), what is the next SoC index?
        # This avoids repeated computation in the inner loop.
        # transition[i, j] = index into soc_grid of next state, or -1 if infeasible
        transition_idx = np.full((n_soc, n_act), -1, dtype=int)
        transition_soc = np.full((n_soc, n_act), np.nan)

        for i, soc in enumerate(self.soc_grid):
            for j, act in enumerate(self.action_grid):
                soc_next = self._soc_transition(soc, act, dt_hours)
                if not np.isnan(soc_next):
                    # Find nearest grid point
                    idx = int(round((soc_next - self.soc_grid[0]) / self.soc_step))
                    idx = np.clip(idx, 0, n_soc - 1)
                    transition_idx[i, j] = idx
                    transition_soc[i, j] = soc_next

        # Precompute stage rewards for each action (price-independent part)
        # reward[j] at price p = -action[j] * p * dt - deg_cost(|action[j]| * dt)
        # Split into: price_coeff[j] = -action[j] * dt, and deg_cost[j]
        price_coeff = -self.action_grid * dt_hours  # revenue coefficient
        if degradation_rate is not None:
            # Flat rate: cost = rate * |action| * dt
            deg_costs = np.array([
                degradation_rate * abs(a) * dt_hours
                for a in self.action_grid
            ])
        else:
            deg_costs = np.array([
                self.battery.degradation.cost_for_throughput(abs(a) * dt_hours)
                for a in self.action_grid
            ])

        # ======================================================================
        # Backward induction
        # ======================================================================
        for t in range(T - 1, -1, -1):
            price = prices[t]
            # Stage reward for each action: revenue - degradation
            stage_rewards = price_coeff * price - deg_costs  # shape (n_act,)

            for i in range(n_soc):
                best_val = -np.inf
                best_act_idx = 0

                for j in range(n_act):
                    next_idx = transition_idx[i, j]
                    if next_idx < 0:
                        continue  # infeasible action

                    val = stage_rewards[j] + V[t + 1, next_idx]
                    if val > best_val:
                        best_val = val
                        best_act_idx = j

                V[t, i] = best_val if best_val > -np.inf else 0.0
                opt_action[t, i] = self.action_grid[best_act_idx]

        # Find value at initial SoC
        soc_init = self.battery.params.soc_initial_mwh
        init_idx = int(round((soc_init - self.soc_grid[0]) / self.soc_step))
        init_idx = np.clip(init_idx, 0, n_soc - 1)
        total_value = V[0, init_idx]

        t_end = _time.perf_counter()

        return DPResult(
            value_functions=V,
            optimal_actions=opt_action,
            total_value=total_value,
            soc_grid=self.soc_grid,
            solve_time_ms=(t_end - t_start) * 1000,
        )

    def simulate(self, result: DPResult, prices: np.ndarray, dt_hours: float = 1.0) -> DPResult:
        """Forward simulate the optimal policy from backward induction.

        Given the optimal action table from solve(), simulate the trajectory
        starting from initial SoC.

        Args:
            result: DPResult from solve()
            prices: same price vector used in solve()
            dt_hours: time step

        Returns:
            Updated DPResult with trajectory fields filled in
        """
        T = len(prices)
        p = self.battery.params

        soc_traj = np.zeros(T + 1)
        action_traj = np.zeros(T)
        profit_traj = np.zeros(T)

        soc_traj[0] = p.soc_initial_mwh

        for t in range(T):
            # Find current SoC grid index
            soc_idx = int(round((soc_traj[t] - self.soc_grid[0]) / self.soc_step))
            soc_idx = np.clip(soc_idx, 0, self.n_soc - 1)

            # Get optimal action
            action = result.optimal_actions[t, soc_idx]
            action_traj[t] = action

            # Compute reward
            profit_traj[t] = self._stage_reward(action, prices[t], dt_hours)

            # Transition
            soc_next = self._soc_transition(soc_traj[t], action, dt_hours)
            soc_traj[t + 1] = soc_next if not np.isnan(soc_next) else soc_traj[t]

        result.soc_trajectory = soc_traj
        result.action_trajectory = action_traj
        result.profit_trajectory = profit_traj

        return result


class DPSolver2D:
    """Backward induction with 2D state: (SoC, cumulative_degradation).

    Demonstrates the curse of dimensionality: adding one state dimension
    multiplies computation by n_deg_points.

    The degradation state tracks total energy throughput. The value function
    now depends on how much cycle life remains — making the problem
    genuinely multi-period (today's cycling affects tomorrow's value).
    """

    def __init__(
        self,
        battery: Battery,
        n_soc_points: int = 51,
        n_deg_points: int = 21,
        n_action_points: int = 21,
        max_throughput_mwh: float = 100.0,
    ):
        """
        Args:
            battery: Battery instance
            n_soc_points: SoC discretization
            n_deg_points: degradation state discretization
            n_action_points: action discretization
            max_throughput_mwh: maximum cumulative throughput to track
        """
        self.battery = battery
        self.n_soc = n_soc_points
        self.n_deg = n_deg_points
        self.n_actions = n_action_points
        self.max_throughput = max_throughput_mwh

        p = battery.params
        self.soc_grid = np.linspace(p.soc_min_mwh, p.soc_max_mwh, n_soc_points)
        self.deg_grid = np.linspace(0.0, max_throughput_mwh, n_deg_points)
        self.action_grid = np.linspace(
            -p.power_capacity_mw, p.power_capacity_mw, n_action_points
        )
        self.soc_step = self.soc_grid[1] - self.soc_grid[0]
        self.deg_step = self.deg_grid[1] - self.deg_grid[0]

    def solve(
        self,
        prices: np.ndarray,
        dt_hours: float = 1.0,
    ) -> dict:
        """Run 2D backward induction.

        State: (SoC, cumulative_throughput)
        Bellman: V_t(soc, deg) = max_a { r(a, price_t) + V_{t+1}(soc', deg') }
        where deg' = deg + |action| * dt

        Returns:
            dict with: value_functions (T+1, n_soc, n_deg), total_value,
                      solve_time_ms, n_states_per_period
        """
        t_start = _time.perf_counter()

        T = len(prices)
        p = self.battery.params
        n_soc = self.n_soc
        n_deg = self.n_deg
        n_act = self.n_actions

        # Value function: V[t, i_soc, i_deg]
        V = np.zeros((T + 1, n_soc, n_deg))

        # Precompute SoC transitions (same as 1D)
        transition_soc_idx = np.full((n_soc, n_act), -1, dtype=int)
        for i, soc in enumerate(self.soc_grid):
            for j, act in enumerate(self.action_grid):
                if act >= 0:
                    soc_next = soc + act * p.efficiency_charge * dt_hours
                else:
                    soc_next = soc + act * (1.0 / p.efficiency_discharge) * dt_hours
                if p.soc_min_mwh - 1e-9 <= soc_next <= p.soc_max_mwh + 1e-9:
                    soc_next = np.clip(soc_next, p.soc_min_mwh, p.soc_max_mwh)
                    idx = int(round((soc_next - self.soc_grid[0]) / self.soc_step))
                    transition_soc_idx[i, j] = np.clip(idx, 0, n_soc - 1)

        # Precompute degradation increments per action
        deg_increments = np.abs(self.action_grid) * dt_hours  # MWh throughput per step

        # Precompute reward components
        price_coeff = -self.action_grid * dt_hours
        deg_costs = np.array([
            self.battery.degradation.cost_for_throughput(abs(a) * dt_hours)
            for a in self.action_grid
        ])

        # Backward induction
        for t in range(T - 1, -1, -1):
            price = prices[t]
            stage_rewards = price_coeff * price - deg_costs

            for i_soc in range(n_soc):
                for i_deg in range(n_deg):
                    best_val = -np.inf

                    for j in range(n_act):
                        # SoC transition
                        next_soc_idx = transition_soc_idx[i_soc, j]
                        if next_soc_idx < 0:
                            continue

                        # Degradation transition
                        next_deg = self.deg_grid[i_deg] + deg_increments[j]
                        if next_deg > self.max_throughput:
                            continue  # exceeded lifetime
                        next_deg_idx = int(round((next_deg - self.deg_grid[0]) / self.deg_step))
                        next_deg_idx = np.clip(next_deg_idx, 0, n_deg - 1)

                        val = stage_rewards[j] + V[t + 1, next_soc_idx, next_deg_idx]
                        if val > best_val:
                            best_val = val

                    V[t, i_soc, i_deg] = best_val if best_val > -np.inf else 0.0

        # Value at initial state
        soc_init_idx = int(round(
            (p.soc_initial_mwh - self.soc_grid[0]) / self.soc_step
        ))
        soc_init_idx = np.clip(soc_init_idx, 0, n_soc - 1)
        total_value = V[0, soc_init_idx, 0]  # start with zero degradation

        t_end = _time.perf_counter()

        return {
            "value_functions": V,
            "total_value": total_value,
            "soc_grid": self.soc_grid,
            "deg_grid": self.deg_grid,
            "solve_time_ms": (t_end - t_start) * 1000,
            "n_states_per_period": n_soc * n_deg,
        }
