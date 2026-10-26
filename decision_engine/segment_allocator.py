"""
decision_engine/segment_allocator.py
=====================================
Rule-based & threshold-based uplift segmenter that maps continuous predicted
ITE scores and baseline churn risk scores into the four classic uplift archetypes.

Uplift Archetypes:
  - Persuadable   : ITE > +tau_min  → Positive treatment response; prioritize for intervention.
  - Sure Thing    : Low churn risk + |ITE| ≈ 0 → Retained without intervention; save budget.
  - Lost Cause    : High churn risk + |ITE| ≈ 0 → Churns regardless; do not spend budget.
  - Do Not Disturb: ITE < -tau_min  → Intervention backfires; explicitly exclude from campaigns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class SegmentResult:
    """
    Summary metrics for a single uplift segment.

    Attributes:
        segment_name      : Human-readable segment label.
        count             : Number of customers in the segment.
        share_pct         : Fraction of the full cohort (0–100).
        avg_ite           : Mean predicted ITE within the segment.
        avg_churn_risk    : Mean baseline churn probability within the segment.
        total_ltv_at_risk : Sum of LTV for customers who would churn without treatment (LTV × P_churn_base).
        unconstrained_net_gain : Expected net revenue gain if ALL customers in the segment
                                 are treated at the given cost-per-treatment.
    """
    segment_name: str
    count: int
    share_pct: float
    avg_ite: float
    avg_churn_risk: float
    total_ltv_at_risk: float
    unconstrained_net_gain: float


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class UpliftSegmenter:
    """
    Maps a scored customer cohort into the four canonical uplift segments using
    explicit ITE magnitude thresholds and baseline churn risk bands.

    Thresholds (all configurable):
        tau_min        : Minimum |ITE| to classify as Persuadable or Do Not Disturb.
                         Customers below this threshold are in the "near-zero effect" band.
        churn_low      : Churn probability ceiling for "Sure Thing" classification.
        churn_high     : Churn probability floor for "Lost Cause" classification.
        cost_per_treat : Per-customer cost of the binary treatment intervention ($).
    """

    SEGMENT_PERSUADABLE     = "Persuadable"
    SEGMENT_SURE_THING      = "Sure Thing"
    SEGMENT_LOST_CAUSE      = "Lost Cause"
    SEGMENT_DO_NOT_DISTURB  = "Do Not Disturb"

    def __init__(
        self,
        tau_min: float = 0.05,
        churn_low: float = 0.25,
        churn_high: float = 0.65,
        cost_per_treat: float = 50.0,
    ) -> None:
        """
        Args:
            tau_min        : ITE magnitude threshold separating persuadables / DND from the neutral zone.
            churn_low      : Churn probability ceiling for Sure Things.
            churn_high     : Churn probability floor for Lost Causes.
            cost_per_treat : Cost in dollars of one binary treatment intervention.
        """
        self.tau_min = tau_min
        self.churn_low = churn_low
        self.churn_high = churn_high
        self.cost_per_treat = cost_per_treat

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def assign_segments(
        self,
        df: pd.DataFrame,
        ite_col: str = "predicted_ite",
        churn_col: str = "churn_risk",
        ltv_col: str = "ltv",
    ) -> pd.DataFrame:
        """
        Assign each customer to one of the four uplift segments and attach the
        label as a new column ``predicted_segment``.

        Priority ordering (to avoid overlap):
          1. Do Not Disturb  – ITE < -tau_min                           (intervention harms)
          2. Persuadable     – ITE >  +tau_min                          (intervention helps)
          3. Lost Cause      – churn_risk > churn_high & |ITE| ≈ 0      (hopeless)
          4. Sure Thing      – churn_risk < churn_low  & |ITE| ≈ 0      (already safe)
          5. Persuadable     – all remaining mid-risk accounts           (default positive)

        Args:
            df        : Customer DataFrame containing at minimum ite_col, churn_col, ltv_col.
            ite_col   : Column name for predicted ITE (tau_hat).
            churn_col : Column name for baseline churn probability.
            ltv_col   : Column name for customer Lifetime Value ($).

        Returns:
            Copy of ``df`` with an added ``predicted_segment`` column.
        """
        out = df.copy()
        ite   = out[ite_col].to_numpy(dtype=float)
        risk  = out[churn_col].to_numpy(dtype=float)

        seg = np.full(len(out), self.SEGMENT_PERSUADABLE, dtype=object)

        # Apply priority ordering
        dnd_mask          = ite < -self.tau_min
        persuadable_mask  = ite >  self.tau_min
        lost_cause_mask   = (~dnd_mask) & (~persuadable_mask) & (risk >= self.churn_high)
        sure_thing_mask   = (~dnd_mask) & (~persuadable_mask) & (~lost_cause_mask) & (risk <= self.churn_low)

        seg[dnd_mask]         = self.SEGMENT_DO_NOT_DISTURB
        seg[persuadable_mask] = self.SEGMENT_PERSUADABLE
        seg[lost_cause_mask]  = self.SEGMENT_LOST_CAUSE
        seg[sure_thing_mask]  = self.SEGMENT_SURE_THING

        out["predicted_segment"] = seg
        return out

    def summarize(
        self,
        df: pd.DataFrame,
        ite_col: str = "predicted_ite",
        churn_col: str = "churn_risk",
        ltv_col: str = "ltv",
    ) -> List[SegmentResult]:
        """
        Compute per-segment summary statistics and unconstrained revenue uplift.

        Returns:
            List of :class:`SegmentResult` objects, one per segment.
        """
        if "predicted_segment" not in df.columns:
            df = self.assign_segments(df, ite_col=ite_col, churn_col=churn_col, ltv_col=ltv_col)

        results: List[SegmentResult] = []
        total_n = len(df)
        segment_order = [
            self.SEGMENT_PERSUADABLE,
            self.SEGMENT_SURE_THING,
            self.SEGMENT_LOST_CAUSE,
            self.SEGMENT_DO_NOT_DISTURB,
        ]

        for seg_name in segment_order:
            sub = df[df["predicted_segment"] == seg_name]
            if sub.empty:
                continue

            n           = len(sub)
            avg_ite     = float(sub[ite_col].mean())
            avg_risk    = float(sub[churn_col].mean())
            ltv_at_risk = float((sub[ltv_col] * sub[churn_col]).sum())

            # Unconstrained net gain: (ITE_i × LTV_i − cost) for each customer,
            # summed. Negative gains mean we'd lose money treating that segment.
            net_gains           = sub[ite_col] * sub[ltv_col] - self.cost_per_treat
            unconstrained_gain  = float(net_gains.sum())

            results.append(
                SegmentResult(
                    segment_name=seg_name,
                    count=n,
                    share_pct=round(n / total_n * 100, 2),
                    avg_ite=round(avg_ite, 4),
                    avg_churn_risk=round(avg_risk, 4),
                    total_ltv_at_risk=round(ltv_at_risk, 2),
                    unconstrained_net_gain=round(unconstrained_gain, 2),
                )
            )

        return results

    def to_dataframe(self, results: List[SegmentResult]) -> pd.DataFrame:
        """Convert a list of SegmentResult objects into a formatted DataFrame."""
        rows = []
        for r in results:
            rows.append({
                "Segment":                r.segment_name,
                "Count":                  r.count,
                "Share (%)":              f"{r.share_pct:.1f}%",
                "Avg ITE":                f"{r.avg_ite:+.4f}",
                "Avg Churn Risk":         f"{r.avg_churn_risk:.3f}",
                "LTV at Risk ($)":        f"${r.total_ltv_at_risk:,.0f}",
                "Unconstrained Net Gain": f"${r.unconstrained_net_gain:,.0f}",
            })
        return pd.DataFrame(rows)
