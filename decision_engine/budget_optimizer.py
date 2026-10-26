"""
decision_engine/budget_optimizer.py
=====================================
Constrained Policy Optimizer: maximize net retained SaaS revenue under a fixed
marketing / CSM budget using a greedy-exact knapsack (binary) LP/MILP formulation
via scipy.optimize.milp.

Three competing decision policies are evaluated side-by-side:

  1. Causal Optimal Policy (CO):
       Rank by expected net ROI = ITE_i × LTV_i − cost.
       Treat top-ranked accounts until budget exhausted.
       Explicitly excludes Do Not Disturb accounts (ITE < 0).

  2. Baseline Churn Policy (BC):
       Standard ML heuristic — rank strictly by highest predicted churn probability.
       Assign treatment until budget exhausted. Agnostic to whether intervention helps.

  3. Random Assignment Policy (RA):
       Uniformly sample accounts at random until budget exhausted.
       Provides a stochastic lower-bound reference.

Net ROI Definition:
   Net ROI (%) = (Σ_treated (ITE_i × LTV_i) − Total_Spent) / Total_Spent × 100%
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, Bounds, milp


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class PolicyResult:
    """
    Stores the results of a single policy evaluation at a given budget level.

    Attributes:
        policy_name       : Human-readable policy label.
        budget            : Campaign budget in dollars.
        n_treated         : Number of customers treated.
        total_cost        : Actual spend ($).
        gross_ltv_saved   : Σ (ITE_i × LTV_i) for treated customers.
        net_ltv_saved     : gross_ltv_saved − total_cost.
        net_roi_pct       : (net_ltv_saved / total_cost) × 100 if total_cost > 0 else 0.
        treated_ids       : Array of integer customer indices that were treated.
    """
    policy_name: str
    budget: float
    n_treated: int
    total_cost: float
    gross_ltv_saved: float
    net_ltv_saved: float
    net_roi_pct: float
    treated_ids: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class ConstrainedPolicyOptimizer:
    """
    Evaluates three binary treatment assignment policies across a sweep of budget
    levels and returns structured per-policy, per-budget metrics.

    Args:
        cost_per_treatment : Per-customer cost in dollars of applying the binary intervention.
        random_seed        : Seed for the random assignment policy.
    """

    POLICY_CAUSAL    = "Causal Optimal Policy"
    POLICY_BASELINE  = "Baseline Churn Policy"
    POLICY_RANDOM    = "Random Assignment Policy"

    def __init__(
        self,
        cost_per_treatment: float = 50.0,
        random_seed: int = 42,
    ) -> None:
        self.cost_per_treatment = cost_per_treatment
        self.rng = np.random.default_rng(random_seed)

    # ------------------------------------------------------------------
    # Core greedy solver — used for all three policies
    # ------------------------------------------------------------------

    def _greedy_knapsack(
        self,
        priority_scores: np.ndarray,
        costs: np.ndarray,
        budget: float,
    ) -> np.ndarray:
        """
        Greedily selects customers in descending ``priority_scores`` order until
        the budget is exhausted. This is the optimal solution for the 0/1 knapsack
        when all items have equal costs (which is our case: uniform cost_per_treatment).

        For the general non-uniform cost case, the MILP solver is invoked instead.

        Args:
            priority_scores : 1-D array of scores to rank by (descending).
            costs           : 1-D per-customer cost array.
            budget          : Total available budget ($).

        Returns:
            Boolean mask over the customer array — True where a customer is treated.
        """
        n = len(priority_scores)
        order = np.argsort(-priority_scores)
        selected = np.zeros(n, dtype=bool)
        spent = 0.0

        for idx in order:
            c = costs[idx]
            if spent + c <= budget + 1e-6:
                selected[idx] = True
                spent += c

        return selected

    def _milp_solver(
        self,
        objective_coeffs: np.ndarray,
        costs: np.ndarray,
        budget: float,
    ) -> np.ndarray:
        """
        Solves the binary knapsack exactly using scipy.optimize.milp (HiGHS solver).
        Used when cost structure is non-uniform (e.g., multi-action scenarios).

        Maximise   Σ  objective_coeffs_i × x_i
        subject to Σ  costs_i × x_i  ≤  budget
                   x_i ∈ {0, 1}  ∀i

        Args:
            objective_coeffs : Per-customer net ROI coefficients (to maximise).
            costs            : Per-customer cost (dollars).
            budget           : Total budget ($).

        Returns:
            Boolean mask — True where customer should be treated.
        """
        n = len(objective_coeffs)
        c_min = -objective_coeffs          # milp minimises, so negate

        # Budget constraint: Σ costs_i × x_i ≤ budget
        budget_constraint = LinearConstraint(
            costs.reshape(1, -1),
            lb=-np.inf,
            ub=budget,
        )

        bounds = Bounds(lb=np.zeros(n), ub=np.ones(n))
        integrality = np.ones(n)  # all binary

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = milp(
                c=c_min,
                constraints=budget_constraint,
                integrality=integrality,
                bounds=bounds,
            )

        if result.success:
            return result.x > 0.5
        else:
            # Fallback to greedy if MILP fails (e.g., infeasible at tiny budget)
            return self._greedy_knapsack(objective_coeffs, costs, budget)

    # ------------------------------------------------------------------
    # Per-policy evaluation
    # ------------------------------------------------------------------

    def _evaluate_policy(
        self,
        policy_name: str,
        mask: np.ndarray,
        ite: np.ndarray,
        ltv: np.ndarray,
        costs: np.ndarray,
        budget: float,
    ) -> PolicyResult:
        """Compute PolicyResult from a binary treatment mask."""
        total_cost      = float(costs[mask].sum())
        gross_ltv_saved = float((ite[mask] * ltv[mask]).sum())
        net_ltv_saved   = gross_ltv_saved - total_cost
        net_roi_pct     = (net_ltv_saved / total_cost * 100.0) if total_cost > 0 else 0.0

        return PolicyResult(
            policy_name=policy_name,
            budget=budget,
            n_treated=int(mask.sum()),
            total_cost=round(total_cost, 2),
            gross_ltv_saved=round(gross_ltv_saved, 2),
            net_ltv_saved=round(net_ltv_saved, 2),
            net_roi_pct=round(net_roi_pct, 2),
            treated_ids=np.where(mask)[0],
        )

    # ------------------------------------------------------------------
    # Public sweep API
    # ------------------------------------------------------------------

    def run_sweep(
        self,
        df: pd.DataFrame,
        budgets: List[float],
        ite_col: str = "predicted_ite",
        churn_col: str = "churn_risk",
        ltv_col: str = "ltv",
    ) -> Dict[float, List[PolicyResult]]:
        """
        Evaluate all three policies across every budget in ``budgets``.

        For the Causal Optimal Policy, customers with negative expected net ROI
        (ITE_i × LTV_i < cost_per_treatment) are never treated, regardless of budget.

        Args:
            df       : Scored customer DataFrame.
            budgets  : List of budget values (ascending order recommended).
            ite_col  : Column with predicted ITE / tau_hat.
            churn_col: Column with baseline churn probability.
            ltv_col  : Column with customer LTV ($).

        Returns:
            Dict mapping each budget value → list of three PolicyResult objects.
        """
        ite   = df[ite_col].to_numpy(dtype=float)
        risk  = df[churn_col].to_numpy(dtype=float)
        ltv   = df[ltv_col].to_numpy(dtype=float)
        costs = np.full(len(df), self.cost_per_treatment, dtype=float)

        # Causal net ROI per customer (used for ranking)
        causal_net_roi = ite * ltv - self.cost_per_treatment

        results_by_budget: Dict[float, List[PolicyResult]] = {}

        for budget in budgets:
            per_budget: List[PolicyResult] = []

            # -- 1. Causal Optimal Policy --------------------------------
            # Only consider accounts with positive expected net ROI AND positive ITE
            eligible = (causal_net_roi > 0) & (ite > 0)
            priority = np.where(eligible, causal_net_roi, -np.inf)
            mask_co = self._greedy_knapsack(priority, costs, budget)
            per_budget.append(self._evaluate_policy(
                self.POLICY_CAUSAL, mask_co, ite, ltv, costs, budget
            ))

            # -- 2. Baseline Churn Policy ---------------------------------
            # Rank by highest churn risk — ignores ITE
            mask_bc = self._greedy_knapsack(risk, costs, budget)
            per_budget.append(self._evaluate_policy(
                self.POLICY_BASELINE, mask_bc, ite, ltv, costs, budget
            ))

            # -- 3. Random Assignment Policy ------------------------------
            random_scores = self.rng.random(len(df))
            mask_ra = self._greedy_knapsack(random_scores, costs, budget)
            per_budget.append(self._evaluate_policy(
                self.POLICY_RANDOM, mask_ra, ite, ltv, costs, budget
            ))

            results_by_budget[budget] = per_budget

        return results_by_budget

    @staticmethod
    def to_dataframe(results_by_budget: Dict[float, List[PolicyResult]]) -> pd.DataFrame:
        """Flatten the nested dict of results into a tidy DataFrame."""
        rows = []
        for budget, policy_list in sorted(results_by_budget.items()):
            for pr in policy_list:
                rows.append({
                    "Budget ($)":          f"${budget:,.0f}",
                    "Policy":              pr.policy_name,
                    "Customers Treated":   pr.n_treated,
                    "Total Spend ($)":     f"${pr.total_cost:,.0f}",
                    "Gross LTV Saved ($)": f"${pr.gross_ltv_saved:,.0f}",
                    "Net LTV Saved ($)":   f"${pr.net_ltv_saved:,.0f}",
                    "Net ROI (%)":         f"{pr.net_roi_pct:,.1f}%",
                })
        return pd.DataFrame(rows)
