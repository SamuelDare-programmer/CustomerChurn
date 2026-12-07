# Customer Churn Prediction and Retention Intelligence

An end-to-end machine-learning project using the IBM Telco Customer Churn dataset. The project explores churn behaviour, builds reproducible preprocessing/model pipelines, evaluates ranking and probability quality, and translates model scores into cautious revenue-exposure estimates.

## Goals

- Identify customers with elevated churn probability.
- Compare a majority-class baseline, Logistic Regression, Random Forest, and XGBoost.
- Evaluate imbalanced classification with ROC-AUC, average precision (PR-AUC), precision, and recall.
- Assess probability calibration before using probabilities in financial estimates.
- Treat decision thresholds as business choices informed by intervention economics, not universal model constants.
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
.venv\\Scripts\\Activate.ps1
# macOS/Linux
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
jupyter notebook eda.ipynb
```

The main notebook expects the source CSV in the repository root. Run it from top to bottom in a clean kernel. Google Colab is also suitable: open `eda.ipynb` from the GitHub branch, ensure the repository data file is available in the runtime, then use **Runtime → Run all**.

## Evaluation protocol

1. Split the data into stratified training and held-out test partitions.
2. Compare Dummy, Logistic Regression, Random Forest, and XGBoost candidates using the same stratified training folds.
3. Select the candidate using mean cross-validated average precision.
4. Fit the selected pipeline on the full training partition and evaluate once on the held-out test partition.
5. Generate out-of-fold probabilities for training rows; use predictions from the training-fitted model for held-out test rows.
6. Report ROC-AUC and average precision for ranking; report Brier score and a calibration curve for probability quality.
7. Keep the held-out test set out of model and threshold tuning. Use training-fold out-of-fold predictions for threshold selection, then confirm once on the test set.

The notebook's feature-ablation experiment compares original predictors with engineered predictors using **Logistic Regression only**. This isolates feature-set differences within that model family; it does not establish the best feature set for Random Forest or XGBoost.

### Executed model comparison

The saved, executed notebook reports the following held-out test metrics and training cross-validation results:

| Candidate | Test ROC-AUC | Test Average Precision | CV ROC-AUC (mean ± SD) | CV Average Precision (mean ± SD) |
|---|---:|---:|---:|---:|
| Dummy Baseline | 0.5000 | 0.2654 | 0.5000 ± 0.0000 | 0.2654 ± 0.0001 |
| Logistic Regression | 0.8387 | 0.6288 | 0.8443 ± 0.0118 | 0.6565 ± 0.0166 |
| Random Forest | 0.8311 | 0.6264 | 0.8337 ± 0.0078 | 0.6247 ± 0.0226 |
| XGBoost | 0.8429 | 0.6560 | 0.8421 ± 0.0093 | 0.6586 ± 0.0164 |

XGBoost was selected because it had the highest mean training-CV average precision. Its lead over Logistic Regression was approximately **0.0021**, which is small relative to the fold-to-fold standard deviation; treat the CV ranking as close rather than conclusive. On this held-out split, XGBoost also had the highest test average precision (**0.6560**). These are results from the saved run, not guarantees of future performance.

### Feature-ablation interpretation

In the current executed notebook run, original features achieved mean five-fold CV average precision of **0.658290**, while original plus all seven engineered features achieved **0.656462**. The difference is approximately **0.00183**, small relative to fold-to-fold standard deviations of about **0.017–0.019**. The engineered set did not demonstrate an incremental gain in this experiment; this is not proof that feature engineering is harmful. The ablation uses Logistic Regression for every feature set and should not be generalized to Random Forest or XGBoost.

## Thresholds and retention economics

There is no universally correct churn threshold. A production decision should consider contact cost, offer/discount cost, expected contribution margin or customer value, and the probability that the intervention prevents churn. The notebook reports threshold trade-offs but leaves cost-based optimization disabled until credible business costs are supplied.

The 0.35 threshold is an illustrative comparison point, not an optimized or validated business threshold. SHAP values and observational churn associations do not establish that changing a feature or offering a discount will cause churn to fall. Validate interventions with controlled experiments or uplift modelling.

## Revenue exposure

Expected monthly revenue exposure is estimated as:

`Expected monthly revenue exposure = sum(churn probability × monthly charges)`

This is a probability-weighted exposure estimate, not guaranteed lost revenue. It is not a lifetime-value estimate and does not assume every flagged customer will leave or remain for a fixed number of months.

Historical training-row probabilities are generated out-of-fold to avoid scoring those rows with a model trained on the same rows. Held-out rows use predictions from the model trained only on the training partition. This historical estimate should not be represented as a forward-looking production forecast.

## Tests

```bash
pytest -q
```

The automated test suite covers the reusable analysis helpers. It does not execute the full notebook; run the notebook end-to-end separately to validate data loading, model training, plots, SHAP, and exports.

## Limitations

- The Telco dataset is a static observational snapshot, not a longitudinal production feed.
- A random stratified split assumes IID data; temporal validation is preferable when timestamped snapshots become available.
- Cross-validation scores and test metrics depend on the split, preprocessing, and model configuration; compare refreshed results rather than relying on stale notebook outputs.
- The ablation experiment currently uses Logistic Regression and should not be generalized to the tree-based candidates.
- Calibration and threshold economics must be rechecked on deployment-representative data.
- Model explanations describe model behaviour and associations, not causal retention levers.
- Confirm currency and commercial assumptions before financial reporting.

## Next steps

The main `eda.ipynb` notebook has a saved end-to-end execution for the four-candidate comparison above. The secondary exploratory notebook `my_eda.ipynb` is separate and should be executed independently if it is to be presented as validated. Next, extend ablation across model families. Validate calibration and threshold economics with real campaign outcomes, add temporal validation when historical snapshots are available, evaluate intervention uplift and expected net value, then package a monitored scoring API.
