# Customer Churn Prediction and Retention Intelligence

An end-to-end machine-learning project using the IBM Telco Customer Churn dataset. The project explores churn behaviour, builds reproducible preprocessing/model pipelines, evaluates ranking and probability quality, and translates model scores into cautious revenue-exposure estimates.

## Goals

- Identify customers with elevated churn probability.
- Compare simple and nonlinear classification models.
- Evaluate imbalanced classification with ROC-AUC, average precision (PR-AUC), recall and precision.
- Assess probability calibration before using probabilities in financial estimates.
- Set thresholds using explicit retention economics rather than an arbitrary universal cutoff.
- Explain model behaviour with SHAP without treating feature associations as causal effects.

## Repository layout

```text
.
├── eda.ipynb
├── my_eda.ipynb
├── Telco-Customer-Churn.csv
├── src/churn_analysis.py
├── tests/test_churn_analysis.py
├── requirements.txt
└── .gitignore
```

Generated customer-level exports are intentionally excluded from version control. Recreate them locally only when needed and handle them as potentially sensitive operational data.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
jupyter notebook eda.ipynb
```

The main notebook expects the source CSV in the repository root. Run it from top to bottom in a clean kernel.

## Evaluation protocol

1. Split the data into stratified training and held-out test partitions.
2. Use cross-validation on the training partition for model comparison.
3. Select the candidate model using mean cross-validated average precision.
4. Generate out-of-fold probabilities for training rows. Use predictions from the training-fitted model for held-out test rows.
5. Report ROC-AUC and average precision for ranking; report Brier score and a calibration curve for probability quality.
6. Keep the held-out test set out of model and threshold tuning. Use training-fold out-of-fold predictions for threshold selection, then confirm once on the test set.

The notebook includes an exploratory feature-ablation comparison between original features and engineered features. Correlation with churn alone is not sufficient evidence that a feature adds predictive value.

## Thresholds and retention economics

There is no universally correct churn threshold. A production decision should consider contact cost, offer/discount cost, expected contribution margin or customer value, and the probability that the intervention prevents churn. The notebook reports threshold trade-offs but leaves cost-based optimization disabled until credible business costs are supplied.

SHAP and observational churn associations do not establish that changing a feature or offering a discount will cause churn to fall. Validate interventions with controlled experiments or uplift modelling.

## Revenue exposure

Expected monthly revenue exposure is estimated as:

`Expected monthly revenue exposure = sum(churn probability × monthly charges)`

This is a probability-weighted exposure estimate, not guaranteed lost revenue. It is not a lifetime-value estimate and does not assume every flagged customer will leave or remain for a fixed number of months.

Historical training-row probabilities are generated out-of-fold to avoid scoring those rows with a model trained on the same rows. Held-out rows use predictions from the model trained only on the training partition.

## Tests

```bash
pytest -q
```

## Limitations

- The Telco dataset is a static observational snapshot, not a longitudinal production feed.
- A random stratified split assumes IID data; temporal validation is preferable when timestamped snapshots become available.
- Calibration and threshold economics must be rechecked on deployment-representative data.
- Model explanations describe model behaviour and associations, not causal retention levers.
- Confirm currency and commercial assumptions before financial reporting.

## Next steps

Validate calibration and threshold economics with real campaign outcomes, add temporal validation when historical snapshots are available, evaluate intervention uplift and expected net value, then package a monitored scoring API.
