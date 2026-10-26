"""
data/synthetic_generator.py
===========================
Generates realistic SaaS customer usage telemetry with ground-truth
Individual Treatment Effects (ITE), counterfactual potential outcomes,
and observational selection bias (confounded treatment assignment).
"""

from typing import Dict, Tuple, Optional, List
import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class SaaSDataGenerator:
    """
    Synthetic SaaS Customer Telemetry Generator with explicit ground-truth
    counterfactuals and heterogeneous treatment effects (ITE).
    
    Generates N customer profiles across 4 distinct causal segments:
      1. Persuadables: Moderate-to-high churn risk, responsive to treatment (ITE > 0).
      2. Sure Things: Low baseline churn risk regardless of treatment (ITE ~ 0).
      3. Lost Causes: Extremely high churn risk, completely disengaged (ITE ~ 0).
      4. Do Not Disturb (Sleeping Dogs): Reaching out triggers cancellation awareness (ITE < 0).
    """
    n_samples: int = 10_000
    random_seed: int = 42

    def __post_init__(self):
        self.rng = np.random.default_rng(self.random_seed)

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        """Numerically stable sigmoid function."""
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    def generate(self) -> pd.DataFrame:
        """
        Generate the synthetic SaaS dataset with features, potential outcomes,
        selection propensity, observed treatment, and observed churn.
        
        Returns:
            pd.DataFrame: DataFrame containing customer features, latent segment,
                          treatment propensity, treatment T, potential outcomes
                          (y0, y1), true ITE, and observed outcome (churn).
        """
        rng = self.rng
        n = self.n_samples

        # -------------------------------------------------------------
        # 1. Feature Generation (X)
        # -------------------------------------------------------------
        # pricing_tier: Basic=0 (40%), Pro=1 (40%), Enterprise=2 (20%)
        pricing_tier = rng.choice([0, 1, 2], size=n, p=[0.40, 0.40, 0.20])

        # monthly_active_days: 0 to 30 days
        base_active = rng.beta(a=2.0, b=2.0, size=n) * 30.0
        active_boost = (pricing_tier - 1) * 2.5
        monthly_active_days = np.clip(np.round(base_active + active_boost), 0, 30).astype(int)

        # feature_usage_intensity: continuous [0.0, 1.0]
        usage_noise = rng.normal(0.0, 0.12, size=n)
        feature_usage_intensity = np.clip(
            (monthly_active_days / 30.0) * 0.70 + (pricing_tier * 0.12) + usage_noise,
            0.0, 1.0
        )

        # support_tickets_opened: int 0 to 15
        lambda_tickets = np.clip(
            2.5 + (30 - monthly_active_days) * 0.18 + rng.normal(0, 0.5, size=n),
            0.5, 12.0
        )
        support_tickets_opened = np.clip(rng.poisson(lambda_tickets), 0, 15).astype(int)

        # contract_tenure_months: int 1 to 60
        tenure_raw = rng.exponential(scale=16.0, size=n) + 1.0
        contract_tenure_months = np.clip(np.round(tenure_raw), 1, 60).astype(int)

        # payment_delay_days: int 0 to 30
        delay_prob = np.clip(
            0.18 + (support_tickets_opened / 15.0) * 0.30 - (monthly_active_days / 30.0) * 0.25,
            0.05, 0.75
        )
        has_delay = rng.binomial(1, delay_prob, size=n)
        delay_days_val = rng.exponential(scale=6.0, size=n) * has_delay
        payment_delay_days = np.clip(np.round(delay_days_val), 0, 30).astype(int)

        # -------------------------------------------------------------
        # 2. Baseline Churn Risk Formulation: P(Y_0 = 1 | X)
        # -------------------------------------------------------------
        z_base = (
            -0.10
            - 0.10 * (monthly_active_days - 15)
            - 1.50 * (feature_usage_intensity - 0.5)
            + 0.20 * (support_tickets_opened - 4)
            + 0.10 * (payment_delay_days - 3)
            - 0.03 * (contract_tenure_months - 15)
            - 0.30 * (pricing_tier - 1)
        )
        p_churn_base = self._sigmoid(z_base)

        # -------------------------------------------------------------
        # 3. Latent Behavioral Segments & Ground Truth ITE tau(X)
        # -------------------------------------------------------------
        # Uplift convention: tau(X) = P(Y_0 = 1 | X) - P(Y_1 = 1 | X)
        # Positive tau means treatment reduces churn.
        segments = np.empty(n, dtype=object)
        true_ite = np.zeros(n, dtype=float)

        # 1. Lost Causes: Extremely high churn risk + low feature engagement
        lost_cause_mask = (p_churn_base >= 0.70) & (feature_usage_intensity <= 0.30)

        # 2. Sure Things: Low baseline churn risk (< 0.25)
        sure_thing_mask = (p_churn_base <= 0.25) & (~lost_cause_mask)

        # 3. Do Not Disturb (Sleeping Dogs, ~10-15% of cohort):
        # Moderate baseline risk (0.25 - 0.65), low support tickets (<= 3),
        # low payment delay (<= 2), low-to-medium active days (<= 14).
        # Unsolicited outreach wakes them up and prompts churn.
        dnd_mask = (
            (p_churn_base > 0.25)
            & (p_churn_base < 0.65)
            & (support_tickets_opened <= 3)
            & (payment_delay_days <= 2)
            & (monthly_active_days <= 14)
            & (~lost_cause_mask)
            & (~sure_thing_mask)
        )

        # 4. Persuadables: High-to-moderate churn risk, responsive accounts
        persuadable_mask = (~lost_cause_mask) & (~sure_thing_mask) & (~dnd_mask)

        segments[sure_thing_mask] = "Sure Thing"
        segments[lost_cause_mask] = "Lost Cause"
        segments[dnd_mask] = "Do Not Disturb"
        segments[persuadable_mask] = "Persuadable"

        # Explicit heterogeneous treatment effects:
        # Persuadables: Strong positive reduction in churn (tau in [0.20, 0.60])
        tau_persuadable = np.clip(
            0.36 + 0.20 * feature_usage_intensity - 0.015 * support_tickets_opened + rng.normal(0, 0.03, size=n),
            0.15, 0.65
        )

        # Do Not Disturb: Negative effect (intervention INCREASES churn by 0.15 to 0.40)
        tau_dnd = -np.clip(
            0.22 + 0.12 * (1.0 - feature_usage_intensity) + rng.normal(0, 0.03, size=n),
            0.10, 0.45
        )

        # Sure Things: Minimal to zero effect (tau ~ 0.0)
        tau_sure_thing = rng.normal(0.01, 0.012, size=n)

        # Lost Causes: Minimal to zero effect (tau ~ 0.0)
        tau_lost_cause = rng.normal(0.00, 0.015, size=n)

        true_ite[persuadable_mask] = tau_persuadable[persuadable_mask]
        true_ite[dnd_mask] = tau_dnd[dnd_mask]
        true_ite[sure_thing_mask] = tau_sure_thing[sure_thing_mask]
        true_ite[lost_cause_mask] = tau_lost_cause[lost_cause_mask]

        # Calculate P(Y_1 = 1 | X) = P(Y_0 = 1 | X) - tau(X)
        p_churn_treat = np.clip(p_churn_base - true_ite, 0.0, 1.0)
        
        # Ensure exact consistency: true_ite = P(Y_0 = 1 | X) - P(Y_1 = 1 | X)
        true_ite = p_churn_base - p_churn_treat

        # Generate binary potential outcomes (Y_0, Y_1)
        y0 = rng.binomial(1, p_churn_base)
        y1 = rng.binomial(1, p_churn_treat)

        # -------------------------------------------------------------
        # 4. Observational Treatment Assignment with Confounding
        # -------------------------------------------------------------
        propensity_logit = (
            -0.20
            + 0.16 * (support_tickets_opened - 4)
            + 0.08 * (payment_delay_days - 3)
            - 0.05 * (monthly_active_days - 15)
            + 0.35 * (pricing_tier - 1)
        )
        propensity_score = self._sigmoid(propensity_logit)
        # Positivity condition
        propensity_score = np.clip(propensity_score, 0.05, 0.95)

        # Treatment assignment T in {0, 1}
        treatment = rng.binomial(1, propensity_score)

        # -------------------------------------------------------------
        # 5. Observed Outcome Y_observed
        # -------------------------------------------------------------
        # Y_observed = Y_1 * T + Y_0 * (1 - T)
        churn_observed = np.where(treatment == 1, y1, y0)

        df = pd.DataFrame({
            "monthly_active_days": monthly_active_days,
            "feature_usage_intensity": np.round(feature_usage_intensity, 4),
            "support_tickets_opened": support_tickets_opened,
            "pricing_tier": pricing_tier,
            "contract_tenure_months": contract_tenure_months,
            "payment_delay_days": payment_delay_days,
            "propensity_score": np.round(propensity_score, 4),
            "treatment": treatment,
            "p_churn_base": np.round(p_churn_base, 4),
            "p_churn_treat": np.round(p_churn_treat, 4),
            "true_ite": np.round(true_ite, 4),
            "y0": y0,
            "y1": y1,
            "churn": churn_observed,
            "segment": segments
        })

        return df


def load_train_test_saas_data(
    n_samples: int = 10_000,
    test_size: float = 0.25,
    random_seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Convenience helper to generate and split SaaS dataset into train/test splits.
    
    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, List[str]]: (train_df, test_df, feature_names)
    """
    generator = SaaSDataGenerator(n_samples=n_samples, random_seed=random_seed)
    df = generator.generate()

    feature_cols = [
        "monthly_active_days",
        "feature_usage_intensity",
        "support_tickets_opened",
        "pricing_tier",
        "contract_tenure_months",
        "payment_delay_days"
    ]

    shuffled_indices = generator.rng.permutation(len(df))
    split_idx = int(len(df) * (1 - test_size))

    train_indices = shuffled_indices[:split_idx]
    test_indices = shuffled_indices[split_idx:]

    train_df = df.iloc[train_indices].reset_index(drop=True)
    test_df = df.iloc[test_indices].reset_index(drop=True)

    return train_df, test_df, feature_cols


if __name__ == "__main__":
    generator = SaaSDataGenerator(n_samples=10_000, random_seed=42)
    df = generator.generate()
    print("Dataset generated successfully. Shape:", df.shape)
    print("\nSegment distribution:")
    print(df["segment"].value_counts(normalize=True))
    print("\nAverage True ITE by segment:")
    print(df.groupby("segment")["true_ite"].mean())
    print("\nOverall Churn rate: {:.2f}%".format(df["churn"].mean() * 100))
    print("Treatment rate: {:.2f}%".format(df["treatment"].mean() * 100))
