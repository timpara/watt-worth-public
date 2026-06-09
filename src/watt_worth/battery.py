"""
BESS physical model: state of charge dynamics, power limits, degradation.

Key class: Battery
- Encapsulates all physical parameters and constraints
- Provides degradation cost calculation (piecewise linear approximation of rainflow)
- Generates LP constraint matrices for a given time horizon

Degradation Model
-----------------
Real lithium-ion degradation depends on depth-of-discharge (DoD) in a nonlinear way:
deeper cycles degrade more per unit energy throughput. True rainflow counting is 
path-dependent and non-convex, making it incompatible with LP formulations.

Our approach: convex relaxation via piecewise linear penalty on energy throughput.
We define degradation cost segments that penalize higher throughput rates more heavily,
approximating the effect that sustained heavy cycling (deep DoD) is more damaging.

The key insight: for LP-compatible degradation, we penalize total energy throughput 
with an increasing marginal cost. This captures the essence of DoD-dependent aging
(more cycling = progressively more expensive) while remaining convex.

Reference: Xu et al. (2018), "Modeling of Lithium-Ion Battery Degradation for Cell Life Assessment"
"""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class BatteryParams:
    """Physical parameters for a lithium-ion BESS.

    Reference asset: 1 MW / 2 MWh (C-rate = 0.5, duration = 2h)
    """

    energy_capacity_mwh: float = 2.0  # MWh
    power_capacity_mw: float = 1.0  # MW (symmetric charge/discharge)
    efficiency_charge: float = 0.93  # one-way charging efficiency
    efficiency_discharge: float = 0.93  # one-way discharging efficiency
    soc_min: float = 0.05  # minimum SoC (fraction)
    soc_max: float = 0.95  # maximum SoC (fraction)
    soc_initial: float = 0.50  # starting SoC (fraction)

    # Degradation: cycle life curve (DoD -> cycles to end-of-life)
    # These define the Wohler curve for the cell chemistry.
    # Typical NMC values calibrated so that cost/MWh INCREASES with DoD
    # (i.e., total lifetime throughput decreases with deeper cycling).
    # Format: (DoD_fraction, cycles_to_EOL)
    cycle_life_curve: list[tuple[float, float]] = field(default_factory=lambda: [
        (0.10, 100000),  # very shallow: 100k cycles, throughput=40000 MWh
        (0.20, 30000),   # shallow: 30k cycles, throughput=24000 MWh
        (0.50, 7000),    # medium: 7k cycles, throughput=14000 MWh
        (0.80, 3500),    # deep: 3.5k cycles, throughput=11200 MWh
        (1.00, 2500),    # full: 2.5k cycles, throughput=10000 MWh
    ])

    # Replacement cost: used to convert degradation into EUR
    replacement_cost_eur_per_kwh: float = 150.0  # battery pack replacement cost

    @property
    def round_trip_efficiency(self) -> float:
        return self.efficiency_charge * self.efficiency_discharge

    @property
    def usable_capacity_mwh(self) -> float:
        return (self.soc_max - self.soc_min) * self.energy_capacity_mwh

    @property
    def soc_min_mwh(self) -> float:
        return self.soc_min * self.energy_capacity_mwh

    @property
    def soc_max_mwh(self) -> float:
        return self.soc_max * self.energy_capacity_mwh

    @property
    def soc_initial_mwh(self) -> float:
        return self.soc_initial * self.energy_capacity_mwh


class DegradationModel:
    """Piecewise linear degradation cost model.

    Converts the cycle-life curve (DoD -> cycles) into a marginal cost
    of energy throughput (EUR/MWh) that can be used in LP formulations.

    The key calculation:
    - At DoD d, the battery can do N(d) cycles before end-of-life
    - Each cycle at DoD d moves (2 * d * capacity) MWh of energy (charge + discharge)
    - Total lifetime throughput at DoD d = N(d) * 2 * d * capacity
    - Cost per MWh throughput at DoD d = replacement_cost / total_lifetime_throughput

    For the LP, we use a piecewise linear convex approximation:
    - Divide daily throughput into segments
    - Each segment has an increasing marginal degradation cost
    - This approximates: light cycling is cheap, heavy cycling is expensive
    """

    def __init__(self, params: BatteryParams):
        self.params = params
        self._compute_cost_curve()

    def _compute_cost_curve(self) -> None:
        """Compute marginal degradation cost at each DoD level.

        Result: self.dod_levels and self.marginal_cost_per_mwh
        These define the piecewise linear cost function.
        """
        p = self.params
        replacement_cost = p.replacement_cost_eur_per_kwh * p.energy_capacity_mwh * 1000  # EUR total

        dod_levels = []
        cost_per_mwh = []

        for dod, cycles in p.cycle_life_curve:
            # Energy throughput per cycle (charge + discharge, in MWh)
            energy_per_cycle = 2 * dod * p.energy_capacity_mwh
            # Total lifetime energy throughput at this DoD
            total_lifetime_mwh = cycles * energy_per_cycle
            # Cost per MWh of throughput
            cost = replacement_cost / total_lifetime_mwh
            dod_levels.append(dod)
            cost_per_mwh.append(cost)

        self.dod_levels = np.array(dod_levels)
        self.cost_per_mwh = np.array(cost_per_mwh)

        # For LP: define throughput segments with increasing marginal cost.
        # Segment k: throughput in [breakpoint[k], breakpoint[k+1]] costs marginal_costs[k] per MWh.
        # Breakpoints correspond to daily equivalent throughput levels.
        self._compute_lp_segments()

    def _compute_lp_segments(self) -> None:
        """Compute piecewise linear segments for LP degradation cost.

        We define segments based on equivalent daily cycling intensity:
        - Segment 1: 0 to 0.5 full cycles/day (light cycling) -> cheapest
        - Segment 2: 0.5 to 1.0 full cycles/day (moderate) -> moderate cost
        - Segment 3: 1.0 to 1.5 full cycles/day (heavy) -> expensive
        - Segment 4: 1.5 to 2.0 full cycles/day (very heavy) -> most expensive

        This maps to equivalent DoD levels via: daily_cycles = throughput / (2 * capacity)
        """
        p = self.params
        cap = p.energy_capacity_mwh

        # Segment boundaries in terms of daily equivalent full cycles
        # Each "full cycle" = 2 * capacity MWh of throughput (charge + discharge)
        daily_cycle_breaks = np.array([0.0, 0.5, 1.0, 1.5, 2.0])

        # Convert to MWh throughput per day (charge + discharge combined)
        self.throughput_breakpoints = daily_cycle_breaks * 2 * cap  # [0, 2, 4, 6, 8] for 2 MWh

        # Marginal cost for each segment: interpolate from cycle life curve
        # Use the DoD that corresponds to each cycling intensity
        # Approximation: avg DoD ~ segment midpoint cycling * capacity / actual_capacity
        segment_dods = np.array([0.20, 0.50, 0.80, 1.00])  # representative DoD for each segment
        self.segment_marginal_costs = np.interp(
            segment_dods, self.dod_levels, self.cost_per_mwh
        )

        self.n_segments = len(self.segment_marginal_costs)

    def cost_for_throughput(self, throughput_mwh: float) -> float:
        """Compute total degradation cost for a given energy throughput.

        Uses piecewise linear cost function (convex, increasing marginal cost).

        Args:
            throughput_mwh: total energy throughput (charge + discharge) in MWh

        Returns:
            Degradation cost in EUR
        """
        total_cost = 0.0
        remaining = throughput_mwh

        for k in range(self.n_segments):
            segment_width = (
                self.throughput_breakpoints[k + 1] - self.throughput_breakpoints[k]
            )
            used_in_segment = min(remaining, segment_width)
            total_cost += used_in_segment * self.segment_marginal_costs[k]
            remaining -= used_in_segment
            if remaining <= 0:
                break

        # If throughput exceeds all segments, charge at highest marginal cost
        if remaining > 0:
            total_cost += remaining * self.segment_marginal_costs[-1]

        return total_cost

    def average_cost_per_mwh(self, avg_dod: float = 0.5) -> float:
        """Average degradation cost per MWh at a given typical DoD.

        Useful for quick estimates and reporting.
        """
        return float(np.interp(avg_dod, self.dod_levels, self.cost_per_mwh))


class Battery:
    """BESS model with degradation tracking.

    Provides:
    - Physical parameter access
    - Degradation cost model
    - LP constraint/objective generation for dispatch optimization
    """

    def __init__(self, params: BatteryParams | None = None):
        self.params = params or BatteryParams()
        self.degradation = DegradationModel(self.params)

    def summary(self) -> dict:
        """Return a summary of battery parameters for display."""
        p = self.params
        return {
            "capacity_mwh": p.energy_capacity_mwh,
            "power_mw": p.power_capacity_mw,
            "duration_h": p.energy_capacity_mwh / p.power_capacity_mw,
            "round_trip_efficiency": p.round_trip_efficiency,
            "usable_capacity_mwh": p.usable_capacity_mwh,
            "soc_range": f"{p.soc_min*100:.0f}%-{p.soc_max*100:.0f}%",
            "degradation_cost_eur_per_mwh_at_50pct_dod": self.degradation.average_cost_per_mwh(0.5),
            "degradation_cost_eur_per_mwh_at_100pct_dod": self.degradation.average_cost_per_mwh(1.0),
        }
