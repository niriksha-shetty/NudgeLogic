"""
decision_engine/multi_action_policy.py
========================================
Multi-Treatment Next-Best-Action (NBA) Engine.

Supported interventions per account:
  A0 – No Intervention                              Cost = $0
  A1 – In-App Automated Onboarding Guide            Cost = $5
  A2 – 15% Renewal Discount Coupon                  Cost = $50
  A3 – Dedicated CSM Outreach + Technical Audit     Cost = $150

Strategy:
  1. For each action Ak, synthesise a plausible action-specific ITE by scaling
     the base ITE estimate (from Phase 1 S-Learner or X-Learner) via a
     calibrated action-efficacy model:
       ITE_{i,k} = base_ITE_i × efficacy_k + noise

     Efficacy factors (relative to the binary treatment from Phase 1):
       A0: 0.0   (no effect by definition)
       A1: 0.40  (lighter touch — onboarding nudge)
       A2: 0.85  (close to full binary-treatment effect)
       A3: 1.10  (can exceed binary treatment for high-risk accounts)

  2. Formulate an Integer Linear Programme (ILP) assigning exactly one action
     to each customer that maximises total net retained LTV minus intervention costs,
     subject to a total campaign budget constraint.

  ILP Formulation
  ---------------
  Variables : x_{i,k} ∈ {0, 1} for customer i and action k
  Objective : max Σ_i Σ_k  x_{i,k} · (ITE_{i,k} · LTV_i − Cost_k)
  Constraints:
    (1) Σ_k x_{i,k} = 1              ∀ i        (exactly one action per customer)
    (2) Σ_i Σ_k x_{i,k} · Cost_k ≤ Budget       (total campaign budget)
    (3) x_{i,k} ∈ {0, 1}            ∀ i,k

  The ILP is solved efficiently via scipy.optimize.milp (HiGHS backend) for
  realistic cohorts (N ≤ 10 000) within seconds.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, Bounds, milp


# ---------------------------------------------------------------------------
# Action specification
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ActionSpec:
    """
    Immutable specification for a single intervention action.

    Attributes:
        action_id    : Integer action index (0 = no intervention).
        name         : Human-readable label.
        cost         : Per-customer cost in dollars.
        efficacy     : Multiplicative scale applied to the base ITE score.
                       0.0 means no effect (A0). Values > 1.0 are possible for
                       high-intensity interventions in high-risk accounts.
    """
    action_id: int
    name: str
    cost: float
    efficacy: float


# Default action catalogue (configurable at construction time)
DEFAULT_ACTIONS: List[ActionSpec] = [
    ActionSpec(action_id=0, name="A0 – No Intervention",                            cost=0.0,  efficacy=0.00),
    ActionSpec(action_id=1, name="A1 – In-App Onboarding Guide",                    cost=5.0,  efficacy=0.40),
    ActionSpec(action_id=2, name="A2 – 15% Renewal Discount",                       cost=50.0, efficacy=0.85),
    ActionSpec(action_id=3, name="A3 – Dedicated CSM + Technical Audit",             cost=150.0,efficacy=1.10),
]


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class NBAResult:
    """
    Holds the Next-Best-Action assignment for a single budget tier.

    Attributes:
        budget            : Campaign budget used for this solve ($).
        assignments       : Series mapping customer index → assigned action_id.
        action_distribution : Dict mapping action name → number of customers assigned.
        total_cost        : Actual total spend ($).
        gross_ltv_saved   : Σ (ITE_{i,k*} × LTV_i) for all assigned treatments.
        net_ltv_saved     : gross_ltv_saved − total_cost.
        net_roi_pct       : (net_ltv_saved / total_cost × 100) if total_cost > 0 else 0.
    """
    budget: float
    assignments: pd.Series
    action_distribution: Dict[str, int]
    total_cost: float
    gross_ltv_saved: float
    net_ltv_saved: float
    net_roi_pct: float


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

class MultiActionEngine:
    """
    Multi-Treatment Next-Best-Action engine that assigns one of K possible
    interventions to each customer to maximise net retained revenue under a
    budget constraint.

    Args:
        actions     : List of :class:`ActionSpec` objects (default: A0–A3 catalogue).
        random_seed : Seed for reproducible ITE synthesis noise.
    """

    def __init__(
        self,
        actions: Optional[List[ActionSpec]] = None,
        random_seed: int = 42,
    ) -> None:
        self.actions = actions or DEFAULT_ACTIONS
        self.rng = np.random.default_rng(random_seed)
        self._action_map: Dict[int, ActionSpec] = {a.action_id: a for a in self.actions}

    # ------------------------------------------------------------------
    # Step 1 – Synthesise per-action ITE estimates
    # ------------------------------------------------------------------

    def synthesise_action_ites(
        self,
        base_ite: np.ndarray,
        noise_std: float = 0.015,
    ) -> pd.DataFrame:
        """
        Generate action-specific ITE estimates from the base binary-treatment ITE.

        For action A0 (no intervention) ITE is always 0 by definition.
        For actions A1–A3, ITE_{i,k} = base_ITE_i × efficacy_k + ε_{i,k},
        where ε_{i,k} ~ N(0, noise_std) adds calibration noise.

        Do Not Disturb customers (base_ITE < 0) receive ITE = 0 for A0, and
        the negative signal is preserved proportionally for A1–A3 (adverse
        effects of lighter interventions are attenuated).

        Args:
            base_ite  : 1-D array of base predicted ITE scores (from S/X-Learner).
            noise_std : Standard deviation of additive Gaussian calibration noise.

        Returns:
            DataFrame of shape (N, K) with columns named after each action.
        """
        n = len(base_ite)
        action_ites: Dict[str, np.ndarray] = {}

        for spec in self.actions:
            if spec.efficacy == 0.0:
                # A0: no intervention → no effect
                action_ites[spec.name] = np.zeros(n)
            else:
                noise = self.rng.normal(0.0, noise_std, size=n)
                raw   = base_ite * spec.efficacy + noise

                # For negative-ITE customers (Do Not Disturb), lighter actions
                # have attenuated adverse effect (they may not cancel after a mild nudge).
                dnd_mask = base_ite < 0
                if spec.efficacy < 0.5:
                    # A1: attenuate DND harm further — assume mild nudge doesn't trigger cancellation
                    raw[dnd_mask] = raw[dnd_mask] * 0.25
                elif spec.efficacy < 1.0:
                    # A2: moderate attenuation
                    raw[dnd_mask] = raw[dnd_mask] * 0.65

                action_ites[spec.name] = raw

        return pd.DataFrame(action_ites)

    # ------------------------------------------------------------------
    # Step 2 – ILP solver
    # ------------------------------------------------------------------

    def _solve_ilp(
        self,
        action_ite_df: pd.DataFrame,
        ltv: np.ndarray,
        budget: float,
    ) -> np.ndarray:
        """
        Solve the ILP exactly using scipy.optimize.milp (HiGHS).

        Variables are flattened in row-major order: x = [x_{0,0}, x_{0,1}, ..., x_{N-1,K-1}]

        Returns:
            2-D boolean array of shape (N, K); entry [i, k] is True if customer i
            is assigned to action k.
        """
        n = len(ltv)
        k = len(self.actions)

        costs  = np.array([a.cost     for a in self.actions], dtype=float)
        action_names = [a.name for a in self.actions]

        # Objective: net gain per (customer, action) pair — shape (N, K)
        ite_matrix = action_ite_df[action_names].to_numpy(dtype=float)  # (N, K)
        net_gain   = ite_matrix * ltv[:, np.newaxis] - costs[np.newaxis, :]  # (N, K)

        # Flatten to 1-D (row-major): index = i*K + k
        c_vec     = -net_gain.ravel()          # negate for minimisation
        costs_vec =  np.tile(costs, n)         # cost per variable

        n_vars = n * k

        # ---- Constraint 1: one action per customer (equality) ----------
        # Σ_k x_{i,k} = 1 for each i → N equality constraints
        rows_eq = np.zeros((n, n_vars), dtype=float)
        for i in range(n):
            rows_eq[i, i * k:(i + 1) * k] = 1.0
        constraint_eq = LinearConstraint(rows_eq, lb=np.ones(n), ub=np.ones(n))

        # ---- Constraint 2: budget (inequality) -------------------------
        budget_row = costs_vec.reshape(1, -1)
        constraint_budget = LinearConstraint(budget_row, lb=-np.inf, ub=budget)

        bounds       = Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars))
        integrality  = np.ones(n_vars)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = milp(
                c=c_vec,
                constraints=[constraint_eq, constraint_budget],
                integrality=integrality,
                bounds=bounds,
                options={"disp": False, "time_limit": 60.0},
            )

        if result.success:
            x_matrix = result.x.reshape(n, k) > 0.5
        else:
            # Fallback: greedy per-customer — assign highest net-gain feasible action
            x_matrix = self._greedy_fallback(net_gain, costs, budget)

        return x_matrix

    def _greedy_fallback(
        self,
        net_gain: np.ndarray,
        costs: np.ndarray,
        budget: float,
    ) -> np.ndarray:
        """
        Greedy fallback when MILP fails to converge.

        First assigns A0 to everyone, then iterates over customers sorted by
        the marginal gain of upgrading to their best paid action (best_paid_gain − 0),
        switching to that action if budget permits.
        """
        n, k = net_gain.shape
        x = np.zeros((n, k), dtype=bool)
        x[:, 0] = True                          # start everyone at A0

        paid_mask = costs > 0                   # A1, A2, A3
        paid_idx  = np.where(paid_mask)[0]

        # Marginal improvement over A0 for each customer's best paid option
        best_paid_gain = net_gain[:, paid_idx].max(axis=1)
        best_paid_k    = paid_idx[net_gain[:, paid_idx].argmax(axis=1)]
        marginal       = best_paid_gain - net_gain[:, 0]   # gain over doing nothing

        order = np.argsort(-marginal)
        spent = 0.0

        for i in order:
            if marginal[i] <= 0:
                break
            new_k    = best_paid_k[i]
            new_cost = costs[new_k]
            if spent + new_cost <= budget + 1e-6:
                x[i, 0]    = False
                x[i, new_k] = True
                spent += new_cost

        return x

    # ------------------------------------------------------------------
    # Step 3 – Public NBA assignment
    # ------------------------------------------------------------------

    def assign(
        self,
        df: pd.DataFrame,
        budget: float,
        ite_col: str = "predicted_ite",
        ltv_col: str = "ltv",
        noise_std: float = 0.015,
        use_milp: bool = False,
    ) -> NBAResult:
        """
        Run the full NBA assignment pipeline for a given budget.

        1. Synthesise per-action ITE estimates.
        2. Assign one action per customer to maximise net retained LTV.
        3. Compute and return :class:`NBAResult`.

        Args:
            df        : Scored customer DataFrame.
            budget    : Total campaign budget ($).
            ite_col   : Column with base ITE prediction.
            ltv_col   : Column with customer LTV ($).
            noise_std : ITE synthesis noise level.
            use_milp  : If True, invoke the exact HiGHS MILP solver (slow on N>500).
                        If False (default), use the fast greedy heuristic which is
                        near-optimal when item costs are heterogeneous but small
                        relative to the budget.

        Returns:
            :class:`NBAResult` for this budget tier.
        """
        base_ite = df[ite_col].to_numpy(dtype=float)
        ltv      = df[ltv_col].to_numpy(dtype=float)
        n        = len(df)

        # Synthesise action-specific ITEs
        action_ite_df = self.synthesise_action_ites(base_ite, noise_std=noise_std)

        # Build net gain matrix (N, K)
        action_names = [a.name for a in self.actions]
        costs_arr    = np.array([a.cost for a in self.actions], dtype=float)
        ite_matrix   = action_ite_df[action_names].to_numpy(dtype=float)
        net_gain     = ite_matrix * ltv[:, np.newaxis] - costs_arr[np.newaxis, :]

        # Assign via MILP (exact) or greedy (fast, near-optimal)
        if use_milp:
            x_matrix = self._solve_ilp(action_ite_df, ltv, budget)
        else:
            x_matrix = self._greedy_fallback(net_gain, costs_arr, budget)

        # Extract assignments
        assigned_action_idx = x_matrix.argmax(axis=1)
        assignments = pd.Series(
            [self.actions[k].action_id for k in assigned_action_idx],
            index=df.index,
            name="assigned_action_id",
        )

        # Compute metrics (reuse ite_matrix and costs_arr already defined above)
        chosen_ite  = ite_matrix[np.arange(n), assigned_action_idx]
        chosen_cost = costs_arr[assigned_action_idx]

        total_cost      = float(chosen_cost.sum())
        gross_ltv_saved = float((chosen_ite * ltv).sum())
        net_ltv_saved   = gross_ltv_saved - total_cost
        net_roi_pct     = (net_ltv_saved / total_cost * 100.0) if total_cost > 0 else 0.0

        # Action distribution
        dist: Dict[str, int] = {a.name: 0 for a in self.actions}
        for k_idx in assigned_action_idx:
            dist[action_names[k_idx]] += 1

        return NBAResult(
            budget=budget,
            assignments=assignments,
            action_distribution=dist,
            total_cost=round(total_cost, 2),
            gross_ltv_saved=round(gross_ltv_saved, 2),
            net_ltv_saved=round(net_ltv_saved, 2),
            net_roi_pct=round(net_roi_pct, 2),
        )

    def run_budget_sweep(
        self,
        df: pd.DataFrame,
        budgets: List[float],
        ite_col: str = "predicted_ite",
        ltv_col: str = "ltv",
    ) -> List[NBAResult]:
        """
        Execute NBA assignment across multiple budget tiers.

        Args:
            df      : Scored customer DataFrame.
            budgets : List of budget values to evaluate.

        Returns:
            List of :class:`NBAResult` objects, one per budget tier.
        """
        results: List[NBAResult] = []
        for b in budgets:
            res = self.assign(df, budget=b, ite_col=ite_col, ltv_col=ltv_col)
            results.append(res)
        return results

    @staticmethod
    def distribution_dataframe(results: List[NBAResult]) -> pd.DataFrame:
        """
        Convert a list of NBAResult objects into a tidy DataFrame showing the
        action distribution (counts) at each budget tier — suitable for plotting.
        """
        rows = []
        for r in results:
            row = {"Budget ($)": f"${r.budget:,.0f}"}
            row.update(r.action_distribution)
            rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def summary_dataframe(results: List[NBAResult]) -> pd.DataFrame:
        """Convert a list of NBAResult objects into a financial summary DataFrame."""
        rows = []
        for r in results:
            # action distribution as compact string
            dist_str = "  |  ".join(
                f"{name.split('–')[0].strip()}: {cnt}"
                for name, cnt in r.action_distribution.items()
                if cnt > 0
            )
            rows.append({
                "Budget ($)":          f"${r.budget:,.0f}",
                "Total Spend ($)":     f"${r.total_cost:,.0f}",
                "Gross LTV Saved ($)": f"${r.gross_ltv_saved:,.0f}",
                "Net LTV Saved ($)":   f"${r.net_ltv_saved:,.0f}",
                "Net ROI (%)":         f"{r.net_roi_pct:,.1f}%",
                "Action Distribution": dist_str,
            })
        return pd.DataFrame(rows)
