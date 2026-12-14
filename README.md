# NudgeLogic

A Enterprise SaaS Customer Churn & Next-Best-Action (Causal ML) Engine.
An end-to-end causal machine learning and decision optimization engine that shifts SaaS customer retention from **predictive churn risk scoring** $P(Y=1 \mid X)$ to **heterogeneous treatment effect (ITE / Uplift) optimization** $\tau(X) = E[Y_0 - Y_1 \mid X]$ and budget-constrained **Next-Best-Action (NBA)** allocation.

By estimating individual-level causal lift rather than raw churn probability, the engine avoids wasting budget on lost causes, prevents counterproductive outreach to "Do Not Disturb" accounts, and delivers **7,150% ROI at $2,500** compared to **185% ROI** for standard churn-risk targeting (a **38x advantage**).

---

## Core Architecture & Pipeline

The system connects synthetic causal telemetry, multiple treatment-effect estimators, uplift evaluation, and integer-programmed action allocation into a single pipeline:

### 1. Synthetic Telemetry & Counterfactuals (`data/synthetic_generator.py`)
- Generates **10,000 realistic SaaS accounts** with behavioral features (`monthly_active_days`, `feature_usage_intensity`, `support_tickets_opened`, `pricing_tier`, `contract_tenure_months`, `payment_delay_days`).
- Simulates observational confounding with realistic propensity scoring (CSMs actively intervene on accounts with elevated ticket volumes and delayed payments).
- Establishes explicit ground-truth potential outcomes $(Y_0, Y_1)$ across **4 latent uplift archetypes**:
  - **Persuadables ($\tau_i > 0$):** High churn risk, active usage; intervention cuts churn from ~54% to ~20%.
  - **Sure Things ($\tau_i \approx 0$):** Low churn risk regardless (~13–14%).
  - **Lost Causes ($\tau_i \approx 0$):** High churn risk, completely disengaged; churns regardless (~86%).
  - **Do Not Disturb ($\tau_i < 0$):** Unsolicited intervention prompts cancellation awareness, increasing churn from ~47% to ~77%.

### 2. Predictive Baseline & Causal Estimators (`models/`)
- **Predictive Baseline Classifier (`models/baseline_churn.py`):**
  - Trains an XGBoost classifier predicting observed churn $P(Y=1 \mid X)$.
  - Reports ROC-AUC, F1-score, and `TreeExplainer` SHAP feature importance.
- **Causal Meta-Learners & Causal Forest (`models/causal_learners.py`):**
  - **S-Learner:** LightGBM modeling outcome with treatment flag $T$ as a covariate.
  - **T-Learner:** Independent LightGBM models trained on control ($T=0$) and treated ($T=1$) cohorts.
  - **X-Learner:** Multi-stage crossover learner with propensity score re-weighting for treatment/control imbalances.
  - **Causal Forest:** Generalized Random Forest (GRF) tailored for heterogeneous treatment effect discovery.

### 3. Uplift Evaluation Suite (`evaluation/uplift_metrics.py`)
- Radcliffe Qini curve and area-based Qini Score calculation.
- Cumulative Gain curves and Uplift AUC.
- Direct ground-truth ITE benchmarks (MAE, RMSE, Pearson $r$, Spearman $\rho$).

### 4. Decision Engine & Constrained NBA Optimization (`decision_engine/`)
- **Uplift Segmenter (`decision_engine/segment_allocator.py`):**
  - Maps predicted ITE scores and churn risk into the 4 uplift archetypes with configurable thresholds.
  - Reports per-segment LTV at risk and unconstrained net revenue gain.
- **Constrained Policy Optimizer (`decision_engine/budget_optimizer.py`):**
  - Combines a greedy knapsack solver (optimal under uniform costs) with an exact HiGHS MILP backend.
  - Benchmarks **Causal Optimal**, **Baseline Churn**, and **Random Assignment** policies across 5 budget tiers.
  - **Key Result:** Causal Optimal achieves **7,150% ROI at $2,500** vs. 185% for Baseline Churn (38x advantage).
- **Multi-Action NBA Engine (`decision_engine/multi_action_policy.py`):**
  - Synthesizes per-action ITE estimates (`A0`–`A3`) from base S-Learner scores using calibrated efficacy factors.
  - Performs greedy near-optimal assignment (<1s for 2,500 customers) with optional exact MILP (`use_milp=True`).
  - Automatically routes high-value accounts to `A3` (CSM outreach) and lower-risk accounts to `A0`/`A1`/`A2`.

---

## Project Structure

```text
causal_churn_engine/
├── data/
│   ├── __init__.py
│   └── synthetic_generator.py        # SaaSDataGenerator with explicit counterfactuals & ITE
├── models/
│   ├── __init__.py
│   ├── baseline_churn.py             # Standard XGBoost Churn Classifier + SHAP
│   └── causal_learners.py            # S-Learner, T-Learner, X-Learner & Causal Forest
├── evaluation/
│   ├── __init__.py
│   └── uplift_metrics.py             # Qini curve, Cumulative Gain, Uplift AUC & ITE metrics
├── decision_engine/
│   ├── __init__.py
│   ├── segment_allocator.py          # UpliftSegmenter — ITE threshold-based cohort assignment
│   ├── budget_optimizer.py           # ConstrainedPolicyOptimizer — greedy knapsack + MILP
│   └── multi_action_policy.py        # MultiActionEngine — A0-A3 NBA assignment
├── main_phase1.py                    # Causal modeling & uplift evaluation pipeline
├── main_phase2.py                    # Decision optimization & multi-action NBA pipeline
├── requirements.txt                  # Production dependency specifications
├── qini_curve.png                    # Qini curves comparing causal policies vs. baselines
├── ite_distribution.png              # True ITE vs. predicted ITE distributions
└── outputs/
    ├── budget_vs_net_roi.png         # Policy ROI comparison curves across budget tiers
    └── nba_action_distribution.png   # NBA action distribution by budget tier
```

---

## Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Causal Modeling & Uplift Evaluation
Trains the baseline classifier and causal estimators, evaluates uplift metrics, and benchmarks predicted vs. true ITE:
```bash
python main_phase1.py
```

### 3. Run Decision Engine & NBA Optimization
Runs uplift segmentation, budget-constrained policy optimization across budget tiers, and multi-action (`A0`–`A3`) allocation:
```bash
python main_phase2.py
```

### 4. Inspect Output Visualizations
- `qini_curve.png`: Evaluates causal policy performance against baseline churn ranking and random targeting.
- `ite_distribution.png`: Compares predicted treatment effects against ground-truth ITE across all causal estimators.
- `outputs/budget_vs_net_roi.png`: Compares net ROI across budget tiers for Causal Optimal, Baseline Churn, and Random Assignment.
- `outputs/nba_action_distribution.png`: Visualizes the distribution of `A0`–`A3` Next-Best-Actions across budget tiers.
