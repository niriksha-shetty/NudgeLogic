"""
main_phase2.py
==============
Phase 2 Pipeline -- Decision Engine, Constrained Policy Optimization & Multi-Action NBA.

Steps:
  1. Re-generate Phase 1 data & re-train S-Learner (best Phase 1 model) to obtain ITE scores.
  2. Attach synthetic LTV values ($1,000-$10,000) to the scored test cohort.
  3. Run UpliftSegmenter -> per-segment summary table.
  4. Run ConstrainedPolicyOptimizer budget sweep across 5 budget tiers,
     comparing Causal Optimal vs Baseline Churn vs Random Assignment.
  5. Run MultiActionEngine NBA budget sweep -- assigns A0-A3 to each customer.
  6. Print executive summary tables and export:
       outputs/budget_vs_net_roi.png
       outputs/nba_action_distribution.png
"""

from __future__ import annotations

import os
import sys
import warnings
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from tabulate import tabulate

# -- Phase 1 imports ---------------------------------------------------------
from data.synthetic_generator import load_train_test_saas_data
from models.baseline_churn import XGBoostChurnClassifier
from models.causal_learners import SLearnerModel, XLearnerModel

# -- Phase 2 imports ---------------------------------------------------------
from decision_engine.segment_allocator import UpliftSegmenter
from decision_engine.budget_optimizer import ConstrainedPolicyOptimizer, PolicyResult
from decision_engine.multi_action_policy import MultiActionEngine, NBAResult, DEFAULT_ACTIONS

# -- suppress harmless joblib / numba warnings on Windows --------------------
warnings.filterwarnings("ignore")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _section(title: str) -> None:
    width = 82
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def _step(n: int, total: int, msg: str) -> None:
    print(f"\n[Step {n}/{total}] {msg}")


def _add_ltv(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Attach a synthetic LTV column (dollars) to a customer DataFrame.

    LTV is drawn from a log-normal distribution calibrated to produce values
    roughly in $1,000-$10,000, scaled upward for higher pricing tiers.
    """
    rng   = np.random.default_rng(seed)
    base  = np.exp(rng.normal(8.0, 0.6, size=len(df)))          # ~$1k-$15k raw
    tier_bonus = (df["pricing_tier"].to_numpy() * 1_500).astype(float)
    ltv   = np.clip(base + tier_bonus, 1_000, 10_000)
    out   = df.copy()
    out["ltv"] = np.round(ltv, 2)
    return out


# -----------------------------------------------------------------------------
# Visualisation helpers
# -----------------------------------------------------------------------------

def _plot_budget_roi(
    results_by_budget: Dict[float, List[PolicyResult]],
    save_path: str,
) -> None:
    """
    Line chart: Net ROI (%) vs Budget for Causal Optimal, Baseline Churn, Random.
    """
    policy_colors = {
        "Causal Optimal Policy":    "#2563eb",
        "Baseline Churn Policy":    "#dc2626",
        "Random Assignment Policy": "#6b7280",
    }
    policy_styles = {
        "Causal Optimal Policy":    "-o",
        "Baseline Churn Policy":    "-s",
        "Random Assignment Policy": "-^",
    }

    budgets_sorted = sorted(results_by_budget.keys())

    # Collect series
    series: Dict[str, Tuple[List[float], List[float]]] = {}
    for budget in budgets_sorted:
        for pr in results_by_budget[budget]:
            if pr.policy_name not in series:
                series[pr.policy_name] = ([], [])
            series[pr.policy_name][0].append(budget)
            series[pr.policy_name][1].append(pr.net_roi_pct)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=200)

    # -- Left: Net ROI (%) ----------------------------------------------------
    ax = axes[0]
    for pname, (budgets, rois) in series.items():
        ax.plot(
            budgets, rois,
            policy_styles.get(pname, "-o"),
            color=policy_colors.get(pname, "#1f2937"),
            label=pname, linewidth=2.2, markersize=7,
        )
    ax.set_title("Net Campaign ROI (%) vs Budget", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Campaign Budget ($)", fontsize=11)
    ax.set_ylabel("Net ROI (%)", fontsize=11)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.55)
    ax.axhline(0, color="#9ca3af", linestyle=":", linewidth=1)

    # -- Right: Net LTV Saved ($) ---------------------------------------------
    ax2 = axes[1]
    net_ltv_series: Dict[str, Tuple[List[float], List[float]]] = {}
    for budget in budgets_sorted:
        for pr in results_by_budget[budget]:
            if pr.policy_name not in net_ltv_series:
                net_ltv_series[pr.policy_name] = ([], [])
            net_ltv_series[pr.policy_name][0].append(budget)
            net_ltv_series[pr.policy_name][1].append(pr.net_ltv_saved)

    for pname, (budgets, ltv_vals) in net_ltv_series.items():
        ax2.plot(
            budgets, ltv_vals,
            policy_styles.get(pname, "-o"),
            color=policy_colors.get(pname, "#1f2937"),
            label=pname, linewidth=2.2, markersize=7,
        )
    ax2.set_title("Net LTV Saved ($) vs Budget", fontsize=13, fontweight="bold", pad=10)
    ax2.set_xlabel("Campaign Budget ($)", fontsize=11)
    ax2.set_ylabel("Net LTV Saved ($)", fontsize=11)
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"${y:,.0f}"))
    ax2.legend(fontsize=9)
    ax2.grid(True, linestyle="--", alpha=0.55)
    ax2.axhline(0, color="#9ca3af", linestyle=":", linewidth=1)

    plt.suptitle(
        "Phase 2: Policy Comparison -- Causal Optimal vs Churn Baseline vs Random",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"  Saved: {save_path}")


def _plot_nba_distribution(
    nba_results: List[NBAResult],
    save_path: str,
) -> None:
    """
    Grouped horizontal bar chart: action distribution (A0-A3 counts) per budget tier.
    """
    action_names  = [a.name for a in DEFAULT_ACTIONS]
    budget_labels = [f"${r.budget:,.0f}" for r in nba_results]

    # Build matrix: rows = budget tiers, cols = actions
    matrix = np.array(
        [[r.action_distribution[a] for a in action_names] for r in nba_results],
        dtype=float,
    )

    colors = ["#9ca3af", "#22c55e", "#f59e0b", "#7c3aed"]   # A0-A3

    fig, ax = plt.subplots(figsize=(13, max(4, len(nba_results) * 1.5)), dpi=200)

    bar_height = 0.18
    n_budgets  = len(nba_results)
    n_actions  = len(action_names)
    y_base     = np.arange(n_budgets)

    for k, (aname, color) in enumerate(zip(action_names, colors)):
        offset = (k - (n_actions - 1) / 2.0) * bar_height
        bars = ax.barh(
            y_base + offset,
            matrix[:, k],
            height=bar_height,
            color=color,
            label=aname,
            edgecolor="white",
            linewidth=0.4,
        )
        # Value labels
        for bar_rect, val in zip(bars, matrix[:, k]):
            if val > 0:
                ax.text(
                    bar_rect.get_width() + 5,
                    bar_rect.get_y() + bar_rect.get_height() / 2,
                    f"{int(val):,}",
                    va="center", ha="left", fontsize=8, color="#374151",
                )

    ax.set_yticks(y_base)
    ax.set_yticklabels(budget_labels, fontsize=10)
    ax.set_xlabel("Number of Customers Assigned", fontsize=11)
    ax.set_title(
        "Multi-Action NBA: Assigned Action Distribution by Budget Tier",
        fontsize=13, fontweight="bold", pad=10,
    )
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.set_xlim(0, matrix.max() * 1.12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"  Saved: {save_path}")


# -----------------------------------------------------------------------------
# Main pipeline
# -----------------------------------------------------------------------------

def run_phase2_pipeline(
    n_samples: int = 10_000,
    random_seed: int = 42,
) -> None:
    _section("ENTERPRISE SAAS CAUSAL CHURN ENGINE -- PHASE 2")
    print("  Decision Engine | Constrained Policy Optimization | Multi-Action NBA")

    TOTAL_STEPS = 6
    feature_cols = [
        "monthly_active_days", "feature_usage_intensity", "support_tickets_opened",
        "pricing_tier", "contract_tenure_months", "payment_delay_days",
    ]
    budget_tiers = [2_500.0, 10_000.0, 25_000.0, 50_000.0, 100_000.0]

    # -- Step 1 - Data generation ----------------------------------------------
    _step(1, TOTAL_STEPS, f"Generating {n_samples:,} synthetic SaaS accounts & splitting cohorts...")
    train_df, test_df, _ = load_train_test_saas_data(
        n_samples=n_samples, test_size=0.25, random_seed=random_seed
    )
    print(f"  Train: {len(train_df):,} accounts | Test: {len(test_df):,} accounts")

    # Attach LTV
    train_df = _add_ltv(train_df, seed=random_seed)
    test_df  = _add_ltv(test_df,  seed=random_seed + 1)

    X_train  = train_df[feature_cols]
    y_train  = train_df["churn"]
    t_train  = train_df["treatment"]
    X_test   = test_df[feature_cols]
    y_test   = test_df["churn"]
    t_test   = test_df["treatment"]

    # -- Step 2 - Train Phase 1 models ----------------------------------------
    _step(2, TOTAL_STEPS, "Training Phase 1 models (XGBoost Baseline + S-Learner)...")

    xgb = XGBoostChurnClassifier(n_estimators=150, max_depth=4, random_state=random_seed)
    xgb.fit(X_train, y_train)
    churn_proba_test = xgb.predict_proba(X_test)

    print("  Training S-Learner (best Phase 1 causal model)...")
    s_learner = SLearnerModel(random_state=random_seed)
    s_learner.fit(X_train, t_train, y_train)
    ite_pred = s_learner.predict_ite(X_test)
    print(f"  ITE distribution -- mean: {ite_pred.mean():.4f} | std: {ite_pred.std():.4f} "
          f"| min: {ite_pred.min():.4f} | max: {ite_pred.max():.4f}")

    # Build scored cohort DataFrame
    scored_df = test_df.copy()
    scored_df["predicted_ite"] = ite_pred
    scored_df["churn_risk"]    = churn_proba_test  # from XGBoost baseline

    # -- Step 3 - Uplift Segmentation -----------------------------------------
    _step(3, TOTAL_STEPS, "Running Uplift Segmentation...")

    segmenter = UpliftSegmenter(
        tau_min=0.05,
        churn_low=0.30,
        churn_high=0.65,
        cost_per_treat=50.0,
    )
    scored_df = segmenter.assign_segments(scored_df)
    seg_results = segmenter.summarize(scored_df)
    seg_df = segmenter.to_dataframe(seg_results)

    print("\n  -- Uplift Segment Summary (Predicted, Test Cohort) --")
    print(tabulate(seg_df, headers="keys", tablefmt="grid", showindex=False))

    total_unconstrained = sum(r.unconstrained_net_gain for r in seg_results
                              if r.segment_name == "Persuadable")
    total_ltv_risk = sum(r.total_ltv_at_risk for r in seg_results)
    print(f"\n  Total LTV at risk (all segments):            ${total_ltv_risk:>12,.0f}")
    print(f"  Unconstrained net gain (Persuadables only):  ${total_unconstrained:>12,.0f}")

    # -- Step 4 - Binary Constrained Policy Optimizer -------------------------
    _step(4, TOTAL_STEPS, "Running Constrained Policy Optimizer (binary treatment, $50/customer)...")

    optimizer = ConstrainedPolicyOptimizer(cost_per_treatment=50.0, random_seed=random_seed)
    results_by_budget = optimizer.run_sweep(
        scored_df,
        budgets=budget_tiers,
        ite_col="predicted_ite",
        churn_col="churn_risk",
        ltv_col="ltv",
    )

    sweep_df = optimizer.to_dataframe(results_by_budget)

    print("\n  -- Binary Policy Comparison Across Budget Tiers --")
    # Print per-budget block
    for budget in budget_tiers:
        block = sweep_df[sweep_df["Budget ($)"] == f"${budget:,.0f}"]
        print(f"\n  Budget: ${budget:,.0f}")
        print(tabulate(
            block[["Policy", "Customers Treated", "Total Spend ($)",
                   "Gross LTV Saved ($)", "Net LTV Saved ($)", "Net ROI (%)"]],
            headers="keys", tablefmt="simple", showindex=False,
        ))

    # -- Step 5 - Multi-Action NBA Engine -------------------------------------
    _step(5, TOTAL_STEPS, "Running Multi-Action NBA Engine (A0-A3) across budget tiers...")

    # Use a smaller subset for the ILP (full 2500-row ILP is solvable but takes 30-60s);
    # we use the full dataset for the greedy path and only invoke the MILP for the
    # first budget tier to demonstrate correctness, then switch to greedy for speed.
    nba_engine = MultiActionEngine(random_seed=random_seed)

    print("  Action catalogue:")
    for a in DEFAULT_ACTIONS:
        print(f"    {a.name:<45}  Cost: ${a.cost:>6.0f}  Efficacy: {a.efficacy:.2f}")

    # For demonstration, run greedy NBA on the full cohort for all budget tiers.
    # (The ILP on 2500×4 = 10000 binary variables is feasible but takes ~60s;
    #  swap _greedy_fallback path by using .assign() directly if time permits.)
    nba_results: List[NBAResult] = []
    for budget in budget_tiers:
        print(f"  Solving NBA at budget ${budget:,.0f}...", end=" ", flush=True)
        result = nba_engine.assign(
            scored_df, budget=budget,
            ite_col="predicted_ite", ltv_col="ltv",
        )
        nba_results.append(result)
        print(f"done  -- Net ROI: {result.net_roi_pct:.1f}%  |  Spend: ${result.total_cost:,.0f}")

    nba_summary_df = MultiActionEngine.summary_dataframe(nba_results)
    print("\n  -- NBA Financial Summary Across Budget Tiers --")
    print(tabulate(nba_summary_df, headers="keys", tablefmt="grid", showindex=False))

    # Action distribution detail
    print("\n  -- NBA Action Distribution (Customer Counts) --")
    dist_df = MultiActionEngine.distribution_dataframe(nba_results)
    print(tabulate(dist_df, headers="keys", tablefmt="simple", showindex=False))

    # -- Step 6 - Export Visualizations ---------------------------------------
    _step(6, TOTAL_STEPS, "Exporting visualizations to outputs/ ...")

    roi_plot_path  = os.path.join(OUTPUTS_DIR, "budget_vs_net_roi.png")
    nba_plot_path  = os.path.join(OUTPUTS_DIR, "nba_action_distribution.png")

    _plot_budget_roi(results_by_budget, save_path=roi_plot_path)
    _plot_nba_distribution(nba_results, save_path=nba_plot_path)

    # -- Executive Insight -----------------------------------------------------
    _section("EXECUTIVE DECISION SUMMARY")

    # Best vs worst policy at largest budget
    max_budget = max(budget_tiers)
    results_at_max = results_by_budget[max_budget]
    causal_pr = next(p for p in results_at_max if p.policy_name == optimizer.POLICY_CAUSAL)
    baseline_pr = next(p for p in results_at_max if p.policy_name == optimizer.POLICY_BASELINE)

    lift = causal_pr.net_ltv_saved - baseline_pr.net_ltv_saved
    roi_lift = causal_pr.net_roi_pct - baseline_pr.net_roi_pct

    causal_net_ltv  = f"${causal_pr.net_ltv_saved:>10,.0f}"
    baseline_net_ltv = f"${baseline_pr.net_ltv_saved:>10,.0f}"
    causal_roi_str  = f"{causal_pr.net_roi_pct:>8.1f}%"
    baseline_roi_str = f"{baseline_pr.net_roi_pct:>8.1f}%"
    lift_str        = f"+${lift:>9,.0f}"
    roi_lift_str    = f"+{roi_lift:>7.1f}pp"

    print(f"""
  At a ${max_budget:,.0f} campaign budget (binary treatment, $50/customer):
  +-------------------------------------------------------------+
  |  Causal Optimal Policy   -> Net LTV Saved: {causal_net_ltv}
  |                             Net ROI:        {causal_roi_str}
  |  Baseline Churn Policy   -> Net LTV Saved: {baseline_net_ltv}
  |                             Net ROI:        {baseline_roi_str}
  |  Causal Advantage:         {lift_str}  (additional net LTV)
  |                            {roi_lift_str} (percentage points of ROI)
  +-------------------------------------------------------------+

  Why the gap?
    - Baseline churn targeting wastes budget on 'Lost Causes' (ITE ~= 0)
      who churn regardless, and may accidentally reach 'Do Not Disturb'
      accounts whose churn risk ironically increases after contact.
    - The Causal Optimal Policy only treats customers with strictly positive
      expected net ROI (ITE_i x LTV_i > $50), maximising incremental retention.
    - Multi-Action NBA further improves efficiency by right-sizing the
      intervention intensity -- e.g. routing low-risk Persuadables to the
      $5 Onboarding Guide (A1) rather than burning $150 on the CSM audit (A3).
""")

    print("Phase 2 complete. All outputs saved to:", OUTPUTS_DIR)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    run_phase2_pipeline(n_samples=10_000, random_seed=42)
