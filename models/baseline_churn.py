"""
models/baseline_churn.py
========================
Standard predictive baseline: XGBoost Churn Classifier.
Predicts standard churn probability P(Y=1 | X) ignoring treatment assignment.
Provides standard evaluation metrics and SHAP feature importance analysis.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix, classification_report
import shap


class XGBoostChurnClassifier:
    """
    Standard predictive baseline model ignoring causal intervention.
    Trained strictly on feature matrix X to predict observed Churn outcome Y.
    """

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        random_state: int = 42,
        eval_metric: str = "logloss"
    ):
        self.model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            eval_metric=eval_metric,
            n_jobs=-1
        )
        self.feature_names: List[str] = []
        self.explainer: Optional[shap.TreeExplainer] = None
        self.is_fitted: bool = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "XGBoostChurnClassifier":
        """
        Fit the XGBoost classifier on feature matrix X and churn label y.
        """
        self.feature_names = list(X.columns)
        self.model.fit(X, y)
        self.is_fitted = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict probability of churn P(Y=1 | X).
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        # Return probability of churn (class 1)
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary churn class.
        """
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)

    def evaluate(self, X: pd.DataFrame, y: pd.Series, threshold: float = 0.5) -> Dict[str, Any]:
        """
        Compute standard supervised classification metrics: ROC-AUC, F1, Confusion Matrix.
        """
        proba = self.predict_proba(X)
        pred = (proba >= threshold).astype(int)

        roc_auc = float(roc_auc_score(y, proba))
        f1 = float(f1_score(y, pred))
        cm = confusion_matrix(y, pred).tolist()
        report = classification_report(y, pred, output_dict=True)

        return {
            "roc_auc": roc_auc,
            "f1_score": f1,
            "confusion_matrix": cm,
            "classification_report": report
        }

    def compute_shap_values(self, X: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Compute SHAP values and mean absolute SHAP importance table.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before computing SHAP values.")
        
        self.explainer = shap.TreeExplainer(self.model)
        shap_vals = self.explainer.shap_values(X)
        
        mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
        shap_importance = pd.DataFrame({
            "feature": self.feature_names,
            "mean_abs_shap": mean_abs_shap
        }).sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True)

        return shap_vals, shap_importance
