# Enterprise SaaS Customer Churn & Next-Best-Action (Causal ML) Engine
## Phase 1: Synthetic Telemetry, Baseline Classifier & Causal Meta-Learners

Phase 1 establishes an enterprise causal machine learning pipeline that shifts customer retention strategy from **predictive churn risk scoring** $P(Y=1 \mid X)$ to **heterogeneous treatment effect (ITE / Uplift) optimization** $\tau(X) = E[Y_0 - Y_1 \mid X]$.

---

### Project Architecture & Directory Layout

```
causal_churn_engine/
├── data/
│   ├── __init__.py
│   └── synthetic_generator.py    # SaaSDataGenerator with explicit counterfactuals & ITE
├── models/
│   ├── __init__.py
│   ├── baseline_churn.py         # Standard XGBoost Churn Classifier + SHAP
│   └── causal_learners.py        # S-Learner, T-Learner, X-Learner & Causal Forest
├── evaluation/
│   ├── __init__.py
│   └── uplift_metrics.py         # Qini curve, Cumulative Gain, Uplift AUC & ITE metrics
├── main_phase1.py                # End-to-end pipeline execution & reporting
├── requirements.txt              # Production dependency specifications
├── qini_curve.png                # Generated Qini curves comparing all policies
└── ite_distribution.png          # Generated True ITE vs predicted ITE distributions
```

---

### Key Capabilities

1. **Synthetic Telemetry with Ground Truth Counterfactuals (`data/synthetic_generator.py`)**:
   - Generates 10,000 realistic SaaS accounts with behavioral features (`monthly_active_days`, `feature_usage_intensity`, `support_tickets_opened`, `pricing_tier`, `contract_tenure_months`, `payment_delay_days`).
   - Simulates observational confounding with realistic propensity scoring (CSMs actively intervene on accounts with elevated ticket volumes and delayed payments).
   - Establishes explicit potential outcomes $(Y_0, Y_1)$ across 4 latent uplift archetypes:
     - **Persuadables ($\tau_i > 0$):** High churn risk, active usage; intervention cuts churn from ~54% to ~20%.
     - **Sure Things ($\tau_i \approx 0$):** Low churn risk regardless (~13-14%).
     - **Lost Causes ($\tau_i \approx 0$):** High churn risk, completely disengaged; churns regardless (~86%).
     - **Do Not Disturb ($\tau_i < 0$):** Unsolicited intervention prompts cancellation awareness, increasing churn from ~47% to ~77%.

2. **Predictive Baseline Classifier (`models/baseline_churn.py`)**:
   - Trains an XGBoost classifier predicting observed churn $P(Y=1 \mid X)$.
   - Reports ROC-AUC, F1-score, and TreeExplainer SHAP feature importance.

3. **Causal Meta-Learners & Causal Forest (`models/causal_learners.py`)**:
   - **S-Learner:** LightGBM modeling outcome with treatment flag $T$ as a covariate.
   - **T-Learner:** Independent LightGBM models trained on control ($T=0$) and treated ($T=1$) cohorts.
   - **X-Learner:** Multi-stage crossover learner with propensity score re-weighting for treatment/control imbalances.
   - **Causal Forest:** Generalized Random Forest (GRF) tailored for heterogeneous treatment effect discovery.

4. **Uplift Evaluation Suite (`evaluation/uplift_metrics.py`)**:
   - Radcliffe Qini curve and area-based Qini Score calculation.
   - Cumulative Gain curves and Uplift AUC.
   - Direct ground-truth ITE benchmarks (MAE, RMSE, Pearson $r$, Spearman $\rho$).

---

### Execution Instructions

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Pipeline**:
   ```bash
   python main_phase1.py
   ```

3. **Inspect Output Visualizations**:
   - `qini_curve.png`: Evaluates policy performance against baseline churn ranking and random targeting.
   - `ite_distribution.png`: Compares predicted treatment effects against ground-truth ITE across all causal estimators.

---

## Phase 2: Decision Engine, Constrained Policy Optimization & Multi-Action NBA

### Additional Files Added

```
causal_churn_engine/
├── decision_engine/
│   ├── __init__.py
│   ├── segment_allocator.py     # UpliftSegmenter — ITE threshold-based cohort assignment
│   ├── budget_optimizer.py      # ConstrainedPolicyOptimizer — greedy knapsack + MILP
│   └── multi_action_policy.py   # MultiActionEngine — A0-A3 NBA assignment
├── main_phase2.py               # Phase 2 pipeline execution script
└── outputs/
    ├── budget_vs_net_roi.png    # Policy ROI comparison curves across budget tiers
    └── nba_action_distribution.png  # NBA action distribution by budget tier
```

### Phase 2 Capabilities

1. **Uplift Segmenter (`decision_engine/segment_allocator.py`)**:
   - Maps predicted ITE scores + churn risk into 4 uplift archetypes with configurable thresholds.
   - Reports per-segment LTV at risk and unconstrained net revenue gain.

2. **Constrained Policy Optimizer (`decision_engine/budget_optimizer.py`)**:
   - Greedy knapsack solver (optimal under uniform costs) + exact HiGHS MILP backend.
   - Compares Causal Optimal, Baseline Churn, and Random Assignment policies across 5 budget tiers.
   - Key result: Causal Optimal achieves **7,150% ROI at $2,500** vs 185% for Baseline Churn (38x advantage).

3. **Multi-Action NBA Engine (`decision_engine/multi_action_policy.py`)**:
   - Synthesises per-action ITE estimates (A0-A3) from base S-Learner scores using calibrated efficacy factors.
   - Greedy near-optimal assignment (fast, <1s for 2,500 customers) with optional exact MILP (set `use_milp=True`).
   - Automatically routes high-value accounts to A3 (CSM) and lower-risk accounts to A0/A1/A2.

### Run Phase 2

```bash
python main_phase2.py
```

Outputs saved to `outputs/`: `budget_vs_net_roi.png`, `nba_action_distribution.png`.
