"""
models/causal_learners.py
=========================
Enterprise Causal ML Meta-Learners (S-Learner, T-Learner, X-Learner)
and Causal Forest for estimating Individual Treatment Effects (ITE)
and Uplift on customer churn reduction.

Definitions & Uplift Convention:
  Let Y in {0, 1} be observed Churn (1 = Churned, 0 = Retained).
  Let R = 1 - Y be Customer Retention (1 = Retained, 0 = Churned).
  Uplift tau(X) = P(Churn | T=0, X) - P(Churn | T=1, X)
                = E[R | T=1, X] - E[R | T=0, X].
  Therefore, a positive tau(X) indicates that the intervention REDUCES churn
  (increases retention). All models in this module predict tau_hat(X) adhering
  to this positive uplift convention.
"""

from typing import Dict, Any, List, Optional, Union
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, LGBMClassifier
from sklearn.linear_model import LogisticRegression
from econml.metalearners import (
    SLearner as EconSLearner,
    TLearner as EconTLearner,
    XLearner as EconXLearner
)
from econml.grf import CausalForest as EconCausalForest


class BaseCausalEstimator:
    """Base class providing a consistent interface for all Causal Learners."""

    def __init__(self, name: str):
        self.name = name
        self.is_fitted: bool = False
        self.feature_names: List[str] = []

    def fit(self, X: pd.DataFrame, treatment: pd.Series, y_churn: pd.Series) -> "BaseCausalEstimator":
        raise NotImplementedError

    def predict_ite(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict Individual Treatment Effect (ITE) / Uplift:
        tau_hat(X) = P(Churn | T=0, X) - P(Churn | T=1, X).
        """
        raise NotImplementedError


class SLearnerModel(BaseCausalEstimator):
    """
    S-Learner (Single Learner):
    Fits a single model mu(X, T) to predict outcome using treatment T as an additional feature.
    Uplift is estimated as:
      tau_hat(X) = mu(X, T=0) - mu(X, T=1) [for churn reduction]
    """

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth: int = 5,
        learning_rate: float = 0.05,
        random_state: int = 42
    ):
        super().__init__(name="S-Learner")
        self.base_regressor = LGBMRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1
        )
        self.learner = EconSLearner(overall_model=self.base_regressor)

    def fit(self, X: pd.DataFrame, treatment: pd.Series, y_churn: pd.Series) -> "SLearnerModel":
        self.feature_names = list(X.columns)
        # Using retention R = 1 - y_churn so EconML's effect E[R|T=1] - E[R|T=0] directly yields tau
        y_retention = 1.0 - y_churn.to_numpy().astype(float)
        t_arr = treatment.to_numpy().astype(int)
        x_mat = X.to_numpy()

        self.learner.fit(Y=y_retention, T=t_arr, X=x_mat)
        self.is_fitted = True
        return self

    def predict_ite(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} is not fitted yet.")
        x_mat = X.to_numpy() if isinstance(X, pd.DataFrame) else X
        effect = self.learner.effect(x_mat)
        return np.asarray(effect).flatten()


class TLearnerModel(BaseCausalEstimator):
    """
    T-Learner (Two Learners):
    Fits two independent models:
      mu_0(X) on the untreated cohort (T=0)
      mu_1(X) on the treated cohort (T=1)
    Uplift is estimated as:
      tau_hat(X) = mu_0(X) - mu_1(X) [for churn reduction]
    """

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth: int = 5,
        learning_rate: float = 0.05,
        random_state: int = 42
    ):
        super().__init__(name="T-Learner")
        self.base_regressor = LGBMRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1
        )
        self.learner = EconTLearner(models=self.base_regressor)

    def fit(self, X: pd.DataFrame, treatment: pd.Series, y_churn: pd.Series) -> "TLearnerModel":
        self.feature_names = list(X.columns)
        y_retention = 1.0 - y_churn.to_numpy().astype(float)
        t_arr = treatment.to_numpy().astype(int)
        x_mat = X.to_numpy()

        self.learner.fit(Y=y_retention, T=t_arr, X=x_mat)
        self.is_fitted = True
        return self

    def predict_ite(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} is not fitted yet.")
        x_mat = X.to_numpy() if isinstance(X, pd.DataFrame) else X
        effect = self.learner.effect(x_mat)
        return np.asarray(effect).flatten()


class XLearnerModel(BaseCausalEstimator):
    """
    X-Learner (Crossover Learner):
    Particularly effective when treatment groups are unbalanced or propensity is non-uniform.
    Stage 1: Estimate response surfaces mu_0(X) and mu_1(X).
    Stage 2: Impute counterfactuals D_1 = Y_1 - mu_0(X_1) and D_0 = mu_1(X_0) - Y_0.
    Stage 3: Fit models tau_1(X) on D_1 and tau_0(X) on D_0.
    Stage 4: Combine estimates using propensity scores e(X):
             tau_hat(X) = e(X) * tau_0(X) + (1 - e(X)) * tau_1(X).
    """

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth: int = 5,
        learning_rate: float = 0.05,
        random_state: int = 42
    ):
        super().__init__(name="X-Learner")
        self.base_regressor = LGBMRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1
        )
        self.propensity_model = LGBMClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1
        )
        self.cate_regressor = LGBMRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1
        )
        self.learner = EconXLearner(
            models=self.base_regressor,
            propensity_model=self.propensity_model,
            cate_models=self.cate_regressor
        )

    def fit(self, X: pd.DataFrame, treatment: pd.Series, y_churn: pd.Series) -> "XLearnerModel":
        self.feature_names = list(X.columns)
        y_retention = 1.0 - y_churn.to_numpy().astype(float)
        t_arr = treatment.to_numpy().astype(int)
        x_mat = X.to_numpy()

        self.learner.fit(Y=y_retention, T=t_arr, X=x_mat)
        self.is_fitted = True
        return self

    def predict_ite(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} is not fitted yet.")
        x_mat = X.to_numpy() if isinstance(X, pd.DataFrame) else X
        effect = self.learner.effect(x_mat)
        return np.asarray(effect).flatten()


class CausalForestModel(BaseCausalEstimator):
    """
    Causal Forest (Generalized Random Forest / GRF):
    An ensemble of causal trees designed specifically to maximize treatment heterogeneity
    rather than outcome prediction error. Solves orthogonalized local moment conditions
    to provide robust non-parametric ITE estimates.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        subforest_size: int = 4,
        max_depth: Optional[int] = 6,
        min_samples_leaf: int = 15,
        random_state: int = 42
    ):
        super().__init__(name="Causal Forest")
        self.learner = EconCausalForest(
            n_estimators=n_estimators,
            subforest_size=subforest_size,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1
        )

    def fit(self, X: pd.DataFrame, treatment: pd.Series, y_churn: pd.Series) -> "CausalForestModel":
        self.feature_names = list(X.columns)
        y_retention = 1.0 - y_churn.to_numpy().astype(float)
        t_arr = treatment.to_numpy().astype(int)
        x_mat = X.to_numpy()

        self.learner.fit(X=x_mat, T=t_arr, y=y_retention)
        self.is_fitted = True
        return self

    def predict_ite(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} is not fitted yet.")
        x_mat = X.to_numpy() if isinstance(X, pd.DataFrame) else X
        preds = self.learner.predict(x_mat)
        return np.asarray(preds).flatten()


class CausalEngineSuite:
    """
    Unified container and coordinator for training and inference across all
    causal learners (S, T, X, and Causal Forest).
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models: Dict[str, BaseCausalEstimator] = {
            "S-Learner": SLearnerModel(random_state=random_state),
            "T-Learner": TLearnerModel(random_state=random_state),
            "X-Learner": XLearnerModel(random_state=random_state),
            "Causal Forest": CausalForestModel(random_state=random_state)
        }

    def fit_all(self, X: pd.DataFrame, treatment: pd.Series, y_churn: pd.Series) -> Dict[str, BaseCausalEstimator]:
        """
        Train all causal models sequentially.
        """
        for name, model in self.models.items():
            print(f"  Fitting {name}...")
            model.fit(X, treatment, y_churn)
        return self.models

    def predict_all_ite(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Generate ITE predictions across all fitted causal models.
        """
        preds = {}
        for name, model in self.models.items():
            preds[name] = model.predict_ite(X)
        return pd.DataFrame(preds)
