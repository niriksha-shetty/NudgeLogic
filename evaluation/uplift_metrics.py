"""
evaluation/uplift_metrics.py
============================
Evaluation metrics for Causal & Uplift ML models:
1. Qini Curve & Qini Score (Area Under Qini Curve vs Random baseline)
2. Cumulative Gain Curve & Uplift AUC (Area Under Uplift Curve)
3. ITE evaluation against Ground Truth (RMSE, MAE, Pearson & Spearman correlation)
4. Policy comparison: Causal Targeting vs Baseline Churn Ranking vs Random targeting
"""

from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def compute_qini_curve(
    treatment: np.ndarray,
    outcome: np.ndarray,
    scores: np.ndarray,
    n_bins: int = 100
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Computes the Qini curve and Qini score for a given policy score.
    
    In the context of churn prevention (where intervention REDUCES churn):
      Let outcome Y in {0, 1} be churn.
      Let retention R = 1 - Y (1 if retained, 0 if churned).
      Incremental retention in targeted cohort:
        Q(k) = n_{t,1}(k) - n_{c,1}(k) * (N_t / N_c)
      where n_{t,1} is the number of retained customers in the treated group,
      and n_{c,1} is the number of retained customers in the control group.
    
    Args:
        treatment: 1D array of binary treatment indicators (0 or 1).
        outcome: 1D array of binary churn indicators (1 = churned, 0 = retained).
        scores: 1D array of predicted uplift/targeting priority scores (higher = prioritize).
        n_bins: Number of points along the population percentile axis.
        
    Returns:
        percentiles: Array of population fractions from 0.0 to 1.0.
        qini_values: Array of cumulative incremental retained customers.
        qini_score: Area between the model's Qini curve and the random diagonal.
    """
    # Retention outcome: 1 if retained, 0 if churned
    retention = 1 - np.asarray(outcome, dtype=int)
    treatment = np.asarray(treatment, dtype=int)
    scores = np.asarray(scores, dtype=float)

    n_samples = len(scores)
    # Sort samples descending by predicted uplift / score
    # Use random noise for stable tie-breaking
    noise = np.random.RandomState(42).uniform(-1e-9, 1e-9, size=n_samples)
    order = np.argsort(-(scores + noise))

    t_sorted = treatment[order]
    r_sorted = retention[order]

    # Total treated and control counts
    N_t = np.sum(t_sorted == 1)
    N_c = np.sum(t_sorted == 0)

    if N_t == 0 or N_c == 0:
        raise ValueError("Both treatment and control observations are required.")

    # Cumulative counts of retained units
    cum_t_retained = np.cumsum((t_sorted == 1) & (r_sorted == 1))
    cum_c_retained = np.cumsum((t_sorted == 0) & (r_sorted == 1))

    # Evaluate at regular population percentiles
    percentiles = np.linspace(0.0, 1.0, n_bins + 1)
    indices = np.clip((percentiles * n_samples).astype(int), 0, n_samples)

    qini_vals = np.zeros(len(percentiles))
    for i, idx in enumerate(indices):
        if idx == 0:
            qini_vals[i] = 0.0
        else:
            n_t1 = cum_t_retained[idx - 1]
            n_c1 = cum_c_retained[idx - 1]
            # Standard Radcliffe Qini formulation
            qini_vals[i] = n_t1 - n_c1 * (N_t / N_c)

    # Random targeting line connects (0, 0) to (1, Q_total)
    total_qini = qini_vals[-1]
    random_line = percentiles * total_qini

    # Qini score is the integrated area between the curve and random baseline
    # Trapezoidal integration
    area_curve = np.trapezoid(qini_vals, percentiles)
    area_random = np.trapezoid(random_line, percentiles)
    qini_score = float(area_curve - area_random)

    return percentiles, qini_vals, qini_score


def compute_cumulative_gain(
    treatment: np.ndarray,
    outcome: np.ndarray,
    scores: np.ndarray,
    n_bins: int = 100
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Computes Cumulative Gain curve (Uplift Curve) and Uplift AUC.
    
    Cumulative Gain at fraction f of the population is:
      Gain(f) = (E[R | T=1, top f] - E[R | T=0, top f]) * N_targeted(f)
    
    Args:
        treatment: 1D array of binary treatment indicators.
        outcome: 1D array of binary churn indicators.
        scores: 1D array of targeting scores.
        n_bins: Number of points along population percentiles.
        
    Returns:
        percentiles: Array of fractions [0.0, 1.0].
        gain_values: Cumulative incremental retained customers.
        uplift_auc: Normalized Area Under the Gain Curve.
    """
    retention = 1 - np.asarray(outcome, dtype=int)
    treatment = np.asarray(treatment, dtype=int)
    scores = np.asarray(scores, dtype=float)

    n_samples = len(scores)
    noise = np.random.RandomState(42).uniform(-1e-9, 1e-9, size=n_samples)
    order = np.argsort(-(scores + noise))

    t_sorted = treatment[order]
    r_sorted = retention[order]

    cum_t = np.cumsum(t_sorted == 1)
    cum_c = np.cumsum(t_sorted == 0)
    cum_t_ret = np.cumsum((t_sorted == 1) & (r_sorted == 1))
    cum_c_ret = np.cumsum((t_sorted == 0) & (r_sorted == 1))

    percentiles = np.linspace(0.0, 1.0, n_bins + 1)
    indices = np.clip((percentiles * n_samples).astype(int), 0, n_samples)

    gains = np.zeros(len(percentiles))
    for i, idx in enumerate(indices):
        if idx == 0:
            gains[i] = 0.0
        else:
            n_t = cum_t[idx - 1]
            n_c = cum_c[idx - 1]
            if n_t > 0 and n_c > 0:
                mean_t = cum_t_ret[idx - 1] / n_t
                mean_c = cum_c_ret[idx - 1] / n_c
                gains[i] = (mean_t - mean_c) * idx
            else:
                gains[i] = 0.0

    # Uplift AUC
    uplift_auc = float(np.trapezoid(gains, percentiles))
    return percentiles, gains, uplift_auc


def evaluate_ite_accuracy(
    predicted_ite: np.ndarray,
    true_ite: np.ndarray
) -> Dict[str, float]:
    """
    Evaluates individual treatment effect predictions against ground truth ITE.
    
    Computes:
      - Root Mean Squared Error (RMSE)
      - Mean Absolute Error (MAE)
      - Pearson Correlation
      - Spearman Rank Correlation
    """
    pred = np.asarray(predicted_ite, dtype=float)
    true = np.asarray(true_ite, dtype=float)

    mae = float(np.mean(np.abs(pred - true)))
    rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
    
    # Correlation metrics
    if np.std(pred) > 1e-9 and np.std(true) > 1e-9:
        pearson_corr = float(np.corrcoef(pred, true)[0, 1])
        # Rank correlation
        pred_ranks = pd.Series(pred).rank().values
        true_ranks = pd.Series(true).rank().values
        spearman_corr = float(np.corrcoef(pred_ranks, true_ranks)[0, 1])
    else:
        pearson_corr = 0.0
        spearman_corr = 0.0

    return {
        "ite_mae": mae,
        "ite_rmse": rmse,
        "pearson_corr": pearson_corr,
        "spearman_corr": spearman_corr
    }


def plot_qini_curves(
    qini_results: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plots the comparative Qini curves for all models alongside random targeting.
    """
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

    # Color palette
    colors = {
        "S-Learner": "#2563eb",
        "T-Learner": "#059669",
        "X-Learner": "#7c3aed",
        "Causal Forest": "#ea580c",
        "Baseline Churn Classifier": "#dc2626",
        "Random Policy": "#6b7280"
    }

    # Reference diagonal from first entry
    first_model = next(iter(qini_results.keys()))
    pcts, first_vals, _ = qini_results[first_model]
    total_qini = first_vals[-1]
    ax.plot(pcts * 100, pcts * total_qini, label="Random Policy (Baseline)", color=colors["Random Policy"], linestyle="--", linewidth=1.8)

    for name, (percentiles, qini_vals, score) in qini_results.items():
        color = colors.get(name, "#1f2937")
        ax.plot(
            percentiles * 100,
            qini_vals,
            label=f"{name} (Qini: {score:.1f})",
            color=color,
            linewidth=2.2
        )

    ax.set_title("Uplift Qini Curves: Incremental Customer Retention vs Targeted Fraction", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Percentage of Customers Targeted (%)", fontsize=12)
    ax.set_ylabel("Cumulative Incremental Retained Customers", fontsize=12)
    ax.legend(loc="lower right", frameon=True, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  Qini curve saved to {save_path}")

    return fig


def plot_ite_distribution(
    true_ite: np.ndarray,
    predicted_ites: Dict[str, np.ndarray],
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plots comparative distributions of True ITE vs Causal Model predicted ITEs.
    """
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    n_models = len(predicted_ites)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4.5), dpi=300, sharey=True)

    if n_models == 1:
        axes = [axes]

    for ax, (name, preds) in zip(axes, predicted_ites.items()):
        sns.histplot(true_ite, bins=35, color="#94a3b8", label="True ITE", stat="density", kde=True, ax=ax, alpha=0.45)
        sns.histplot(preds, bins=35, color="#2563eb", label=f"Predicted ({name})", stat="density", kde=True, ax=ax, alpha=0.55)
        ax.set_title(f"{name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Individual Treatment Effect (ITE)", fontsize=10)
        ax.set_ylabel("Density", fontsize=10)
        ax.legend(loc="upper right", fontsize=9)
        ax.axvline(0, color="#ef4444", linestyle="--", linewidth=1.2, alpha=0.8)

    plt.suptitle("ITE Distributions: Ground Truth vs Model Estimates", fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  ITE distribution plot saved to {save_path}")

    return fig
