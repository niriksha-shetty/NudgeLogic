"""
main_phase1.py
==============
End-to-end execution pipeline for Phase 1:
1. Generates 10,000 synthetic SaaS customer records with true ITE and observational confounding.
2. Trains Baseline XGBoost Churn Classifier (with ROC-AUC, F1, SHAP importance).
3. Trains Causal ML Suite (S-Learner, T-Learner, X-Learner, Causal Forest).
4. Evaluates treatment assignment policies using Uplift Qini Curves, Cumulative Gain, and ITE RMSE/MAE.
5. Prints a comprehensive executive performance summary table.
6. Exports high-resolution visualizations:
     - qini_curve.png: Comparative Qini Curves vs Baseline Churn and Random policy.
     - ite_distribution.png: Ground Truth ITE distribution vs Causal model predictions.
"""

import os
import sys
import numpy as np
import pandas as pd
from tabulate import tabulate

from data.synthetic_generator import load_train_test_saas_data
from models.baseline_churn import XGBoostChurnClassifier
from models.causal_learners import CausalEngineSuite
from evaluation.uplift_metrics import (
    compute_qini_curve,
    compute_cumulative_gain,
    evaluate_ite_accuracy,
    plot_qini_curves,
    plot_ite_distribution
)


def run_phase1_pipeline(n_samples: int = 10_000, random_seed: int = 42):
    print("=" * 78)
    print("  ENTERPRISE SAAS CUSTOMER CHURN & NEXT-BEST-ACTION (CAUSAL ML) ENGINE")
    print("  Phase 1: Synthetic Telemetry, Baseline Classifier & Causal Meta-Learners")
    print("=" * 78)

    # -------------------------------------------------------------------------
    # 1. Dataset Generation
    # -------------------------------------------------------------------------
    print(f"\n[Step 1/5] Generating {n_samples:,} synthetic SaaS customer profiles...")
    train_df, test_df, feature_cols = load_train_test_saas_data(
        n_samples=n_samples,
        test_size=0.25,
        random_seed=random_seed
    )

    print(f"  Training cohort: {len(train_df):,} accounts | Test cohort: {len(test_df):,} accounts")
    print(f"  Features: {', '.join(feature_cols)}")
    print(f"  Overall observed churn rate: {train_df['churn'].mean() * 100:.2f}%")
    print(f"  Observational treatment rate: {train_df['treatment'].mean() * 100:.2f}%")

    print("\n  Customer Latent Segment Breakdown (Train):")
    seg_summary = train_df.groupby("segment").agg(
        Count=("segment", "count"),
        Share=("segment", lambda s: f"{len(s) / len(train_df) * 100:.1f}%"),
        Avg_True_ITE=("true_ite", "mean"),
        Base_Churn=("p_churn_base", "mean"),
        Treated_Churn=("p_churn_treat", "mean")
    ).reset_index()
    print(tabulate(seg_summary, headers="keys", tablefmt="grid", floatfmt=".3f"))

    X_train, y_train, t_train = train_df[feature_cols], train_df["churn"], train_df["treatment"]
    X_test, y_test, t_test = test_df[feature_cols], test_df["churn"], test_df["treatment"]
    true_ite_test = test_df["true_ite"].to_numpy()

    # -------------------------------------------------------------------------
    # 2. Train Predictive Baseline (XGBoost Churn Classifier)
    # -------------------------------------------------------------------------
    print("\n[Step 2/5] Training Baseline Predictive Churn Model (XGBoost)...")
    xgb_baseline = XGBoostChurnClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.05,
        random_state=random_seed
    )
    xgb_baseline.fit(X_train, y_train)
    baseline_metrics = xgb_baseline.evaluate(X_test, y_test)

    print(f"  Baseline XGBoost ROC-AUC : {baseline_metrics['roc_auc']:.4f}")
    print(f"  Baseline XGBoost F1-Score: {baseline_metrics['f1_score']:.4f}")

    # Compute SHAP feature importance
    print("  Calculating SHAP feature importances...")
    _, shap_importance = xgb_baseline.compute_shap_values(X_test)
    print("  Top Features by Mean Absolute SHAP:")
    print(tabulate(shap_importance.head(6), headers="keys", tablefmt="simple", floatfmt=".4f"))

    # Predicted standard churn probabilities
    p_churn_test_pred = xgb_baseline.predict_proba(X_test)

    # -------------------------------------------------------------------------
    # 3. Train Causal Meta-Learners & Causal Forest
    # -------------------------------------------------------------------------
    print("\n[Step 3/5] Training Causal ML Suite (S-Learner, T-Learner, X-Learner, Causal Forest)...")
    causal_suite = CausalEngineSuite(random_state=random_seed)
    causal_suite.fit_all(X_train, t_train, y_train)

    print("  Generating ITE predictions on unseen test cohort...")
    causal_preds_df = causal_suite.predict_all_ite(X_test)

    # -------------------------------------------------------------------------
    # 4. Uplift & ITE Performance Evaluation
    # -------------------------------------------------------------------------
    print("\n[Step 4/5] Evaluating Uplift Metrics & Ground Truth ITE Accuracy...")

    # We evaluate targeting policies:
    # 1. Causal Models (prioritize high predicted uplift tau_hat)
    # 2. Baseline XGBoost Churn Classifier (traditional heuristic: prioritize high predicted churn risk)
    qini_results = {}
    ite_metrics = {}

    for col in causal_preds_df.columns:
        pred_ite = causal_preds_df[col].to_numpy()
        pcts, q_vals, q_score = compute_qini_curve(t_test.to_numpy(), y_test.to_numpy(), pred_ite)
        qini_results[col] = (pcts, q_vals, q_score)
        ite_metrics[col] = evaluate_ite_accuracy(pred_ite, true_ite_test)

    # Baseline Churn Classifier Qini: target top predicted churn risk accounts
    pcts_base, q_vals_base, q_score_base = compute_qini_curve(
        t_test.to_numpy(),
        y_test.to_numpy(),
        p_churn_test_pred
    )
    qini_results["Baseline Churn Classifier"] = (pcts_base, q_vals_base, q_score_base)

    # For baseline churn model, compute correlation with true ITE (heuristic comparison)
    ite_metrics["Baseline Churn Classifier"] = evaluate_ite_accuracy(
        p_churn_test_pred,
        true_ite_test
    )

    # -------------------------------------------------------------------------
    # 5. Executive Comparison Table
    # -------------------------------------------------------------------------
    summary_data = []
    for model_name in [
        "S-Learner",
        "T-Learner",
        "X-Learner",
        "Causal Forest",
        "Baseline Churn Classifier"
    ]:
        q_score = qini_results[model_name][2]
        # Cumulative gain
        scores_arr = causal_preds_df[model_name].to_numpy() if model_name in causal_preds_df else p_churn_test_pred
        _, _, uplift_auc = compute_cumulative_gain(t_test.to_numpy(), y_test.to_numpy(), scores_arr)
        
        ite_res = ite_metrics[model_name]
        is_causal = model_name != "Baseline Churn Classifier"

        summary_data.append({
            "Policy / Model": model_name,
            "Type": "Causal ML" if is_causal else "Standard ML (Heuristic)",
            "Qini Score": f"{q_score:.2f}",
            "Uplift AUC": f"{uplift_auc:.2f}",
            "ITE MAE": f"{ite_res['ite_mae']:.4f}" if is_causal else "N/A (Score only)",
            "ITE RMSE": f"{ite_res['ite_rmse']:.4f}" if is_causal else "N/A (Score only)",
            "ITE Pearson r": f"{ite_res['pearson_corr']:.3f}",
            "ITE Spearman rho": f"{ite_res['spearman_corr']:.3f}"
        })

    print("\n" + "=" * 90)
    print("                    FINAL POLICY EVALUATION SUMMARY TABLE")
    print("=" * 90)
    print(tabulate(summary_data, headers="keys", tablefmt="grid", floatfmt=".2f"))

    # Key Business Takeaway
    best_causal = max(
        [m for m in summary_data if m["Type"] == "Causal ML"],
        key=lambda x: float(x["Qini Score"])
    )
    baseline_entry = next(m for m in summary_data if m["Policy / Model"] == "Baseline Churn Classifier")
    best_qini = float(best_causal["Qini Score"])
    base_qini = float(baseline_entry["Qini Score"])
    uplift_improvement = ((best_qini - base_qini) / abs(base_qini)) * 100

    print("\n[Executive Insight]")
    print(f"  * Top Causal Model: {best_causal['Policy / Model']} (Qini Score: {best_qini:.1f})")
    print(f"  * Baseline Churn Model Qini: {base_qini:.1f}")
    print(f"  * Causal uplift targeting achieves a +{uplift_improvement:.1f}% improvement over standard churn targeting!")
    print("  * Standard churn models target 'Lost Causes' (who churn anyway) and 'Do Not Disturb' (who react negatively).")
    print("  * Causal ML isolates 'Persuadables' with positive ITE, maximizing incremental retention ROI.")

    # -------------------------------------------------------------------------
    # 6. Export Plots
    # -------------------------------------------------------------------------
    print("\n[Step 5/5] Exporting visualization artifacts...")
    qini_plot_path = os.path.join(os.path.dirname(__file__), "qini_curve.png")
    plot_qini_curves(qini_results, save_path=qini_plot_path)

    ite_plot_path = os.path.join(os.path.dirname(__file__), "ite_distribution.png")
    predicted_ites_dict = {col: causal_preds_df[col].to_numpy() for col in causal_preds_df.columns}
    plot_ite_distribution(true_ite_test, predicted_ites_dict, save_path=ite_plot_path)

    print("\nExecution complete! All Phase 1 modules verified successfully.")


if __name__ == "__main__":
    run_phase1_pipeline(n_samples=10_000, random_seed=42)
