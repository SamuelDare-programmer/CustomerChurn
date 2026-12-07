# CustomerChurn — Milestone 4 Handoff

> **Purpose:** This document is the durable project handoff for continuing the CustomerChurn repository in a fresh ChatGPT conversation.
>
> **Repository:** [SamuelDare-programmer/CustomerChurn](https://github.com/SamuelDare-programmer/CustomerChurn)  
> **Baseline branch:** `main`  
> **Handoff prepared:** 7 December 2026  
> **Project status:** Milestones 1–3 merged; user has confirmed the merge commit is on `main` and post-merge CI is green.

---

## 1. Instructions for the next working session

1. Start by inspecting the current repository state on `main`; do not assume this document is more current than the code.
2. Read this handoff and the current `README.md`, then inspect the source, tests, notebooks, and GitHub Actions workflow before changing anything.
3. Treat `main` as the stable baseline. Create a dedicated branch for Milestone 4 work; do not commit implementation changes directly to `main`.
4. Confirm the exact Milestone 4 scope against the project roadmap and the user before making broad architectural changes. The candidate workstreams in this document are a technically grounded proposed sequence based on the README's stated next steps, not evidence that every item has already been formally approved as Milestone 4 scope.
5. Make changes incrementally, add or update tests, run the test suite, inspect the diff, and report concrete commit/CI results. Do not claim notebook execution unless the notebook has actually been run end-to-end.

## 2. Project overview

CustomerChurn is an end-to-end machine-learning project using the IBM Telco Customer Churn dataset. Its aim is to analyse customer churn, compare predictive models, assess probability quality, explain model behaviour, and translate predictions into cautious retention and revenue-exposure insights.

The project is intended to demonstrate sound applied data-science and ML engineering practices, not merely maximize a single model metric.

### Core objectives

- Identify customers with elevated churn probability.
- Compare a Dummy baseline, Logistic Regression, Random Forest, and XGBoost.
- Evaluate imbalanced classification with ROC-AUC and average precision (AP / PR-AUC).
- Assess probability calibration separately from ranking performance.
- Treat thresholds as business decisions informed by intervention economics.
- Explain model behaviour with SHAP while avoiding causal claims.
- Keep reusable analytical logic in tested Python modules rather than burying everything in notebooks.

## 3. Repository and implementation baseline

The README documents this principal layout:

```text
.
├── eda.ipynb
├── my_eda.ipynb
├── Telco-Customer-Churn.csv
├── src/
│   └── churn_analysis.py
├── tests/
│   └── test_churn_analysis.py
├── requirements.txt
└── .gitignore
```

The merged work also includes project test configuration and a test-specific dependency file (for example, `pytest.ini` and `requirements-test.txt`), plus the GitHub Actions workflow under `.github/workflows/`. Verify exact paths on `main` before relying on this illustrative tree.

### Important files

- **`eda.ipynb`** — primary end-to-end notebook. The saved notebook has been executed and reviewed for the four-model comparison.
- **`my_eda.ipynb`** — secondary exploratory notebook. It has not been independently validated end-to-end; do not describe it as executed or production-ready.
- **`src/churn_analysis.py`** — reusable evaluation and business-metric helpers.
- **`tests/test_churn_analysis.py`** — automated unit tests for reusable helpers.
- **`requirements.txt`** — full notebook/project dependencies.
- **`requirements-test.txt`** — lighter test dependencies used by CI.
- **`README.md`** — project setup, methodology, current reported results, limitations, and next-step notes.
- **`.github/workflows/`** — GitHub Actions workflow named **Python tests**.

### Setup and test commands

Use a virtual environment and install the appropriate dependencies:

```bash
python -m venv .venv

# Windows PowerShell
.venv\\Scripts\\Activate.ps1

# macOS/Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pytest -q
```

For a notebook-focused environment, install `requirements.txt` and run `eda.ipynb` from a clean kernel. The main notebook expects `Telco-Customer-Churn.csv` in the repository root.

The GitHub Actions workflow runs automated tests on Python 3.11 using `requirements-test.txt`. Keep local instructions and CI configuration aligned when changing supported Python versions or dependencies.

**Notebook setup warning:** The reviewed notebook's initial setup cell contained a clone command targeting the old `improvement/statistical-correctness-and-engineering` branch. That branch was merged into `main`. Before presenting or relying on the notebook's Colab bootstrap instructions, update the clone command to use the canonical `main` branch (or a deliberate release/tag). Verify this in the actual notebook before editing.

## 4. Completed work — Milestones 1–3

The user has confirmed that the improvement PR was merged, the merge commit is on `main`, and post-merge CI passed. The earlier PR was:

- **PR #1:** [Improve churn evaluation, feature validation and project quality](https://github.com/SamuelDare-programmer/CustomerChurn/pull/1)
- Previous working branch: `improvement/statistical-correctness-and-engineering`
- The changes from that branch are now integrated into `main`. Use `main` as the baseline; do not continue development on the old branch without first checking its status.

### 4.1 Model comparison completed

The candidate comparison includes:

1. DummyClassifier baseline
2. Logistic Regression
3. Random Forest
4. XGBoost

Random Forest was added after an audit found that it was missing from the planned comparison. The comparison uses a consistent stratified cross-validation evaluation and reports ROC-AUC and average precision.

### 4.2 Statistical and evaluation corrections completed

- The workflow distinguishes ranking metrics (ROC-AUC and AP) from probability-quality assessment (including Brier score and calibration curve).
- Candidate selection is based on mean training cross-validation average precision.
- The held-out test partition is reserved for final evaluation rather than model selection.
- Training-row predictions used for historical estimates are generated out-of-fold; held-out test predictions come from a model fitted on the training partition.
- Threshold selection is treated as a business decision. The 0.35 threshold is explicitly illustrative, not an optimized business threshold.
- Revenue exposure is described as probability-weighted exposure, not guaranteed revenue loss or customer lifetime value.
- SHAP explanations and observational associations are not presented as proof of causal retention levers.

### 4.3 Feature-ablation interpretation corrected

The ablation experiment compares feature sets using Logistic Regression only. The saved run showed:

| Feature set | Mean five-fold CV average precision |
|---|---:|
| Original features | 0.658290 |
| Original + all seven engineered features | 0.656462 |

The difference is approximately 0.00183, small relative to fold-to-fold standard deviations of roughly 0.017–0.019. The correct conclusion is that the engineered feature set did not demonstrate an incremental gain in this experiment. This is not proof that feature engineering is harmful, and the result must not be generalized to Random Forest or XGBoost.

### 4.4 Reusable helpers and tests

The reusable module includes helpers for:

- Probability-weighted expected monthly revenue exposure.
- Threshold trade-off metrics, with optional supplied false-positive and false-negative costs.
- Probability metrics including ROC-AUC, average precision, and Brier score.

Unit tests cover representative calculations, invalid inputs, shape mismatches, threshold trade-offs, and probability metrics.

### 4.5 Documentation and CI

- README and notebook narrative were corrected to reflect the actual four-candidate experiment and its limitations.
- A GitHub Actions workflow named **Python tests** runs `pytest -q`.
- The user confirmed the post-merge CI run is green.

## 5. Recorded model results

The merged README reports the following results from the saved, executed `eda.ipynb` run:

| Candidate | Test ROC-AUC | Test AP | CV ROC-AUC (mean ± SD) | CV AP (mean ± SD) |
|---|---:|---:|---:|---:|
| Dummy Baseline | 0.5000 | 0.2654 | 0.5000 ± 0.0000 | 0.2654 ± 0.0001 |
| Logistic Regression | 0.8387 | 0.6288 | 0.8443 ± 0.0118 | 0.6565 ± 0.0166 |
| Random Forest | 0.8311 | 0.6264 | 0.8337 ± 0.0078 | 0.6247 ± 0.0226 |
| XGBoost | 0.8429 | 0.6560 | 0.8421 ± 0.0093 | 0.6586 ± 0.0164 |

XGBoost was selected because it had the highest mean training-CV AP. Its advantage over Logistic Regression was approximately 0.0021, small relative to fold-to-fold variability; treat the CV ranking as close, not decisive. XGBoost also had the highest AP on this particular held-out split. These are recorded experiment results, not guarantees of future or production performance.

## 6. Known limitations and items not yet validated

1. **Secondary notebook:** `my_eda.ipynb` has not been independently run end-to-end.
2. **Ablation scope:** the feature-ablation experiment is Logistic Regression-only.
3. **Static dataset:** the Telco dataset is an observational snapshot, not a longitudinal production feed.
4. **Validation strategy:** a random stratified split assumes IID observations. Temporal validation is preferable if timestamped snapshots become available.
5. **Threshold economics:** credible campaign/contact/offer costs and retention outcomes are not yet available to optimize a business threshold.
6. **Causal impact:** predictive importance and SHAP do not show which interventions will prevent churn. Controlled experiments or uplift modelling are needed.
7. **Calibration:** calibration must be rechecked on deployment-representative data.
8. **Production readiness:** the current project is an analytical ML project; do not imply that it already has a deployed, monitored scoring service.
9. **Commercial assumptions:** confirm currency, contribution margin, offer costs, and other commercial assumptions before financial reporting.

## 7. Proposed Milestone 4 direction

The current README's next-step recommendations suggest moving from a sound analytical baseline toward more robust model validation and business decision quality. Confirm the official milestone scope with the user before implementation. A sensible ordered plan is:

### Workstream A — Strengthen model and feature validation

- Extend feature ablation to Logistic Regression, Random Forest, and XGBoost using leakage-safe pipelines and identical splits/folds.
- Compare engineered feature groups rather than only a single all-features bundle.
- Report mean and standard deviation across folds; where practical, use paired fold-level comparisons and avoid overclaiming small differences.
- Confirm that all preprocessing, feature selection, and calibration steps are fitted inside training folds.

**Acceptance evidence:** reproducible comparison tables/plots, tests for reusable evaluation code, and cautious interpretation of uncertainty.

### Workstream B — Calibration and decision-threshold analysis

- Inspect calibration curves and Brier scores for candidate models.
- Evaluate calibration methods only with leakage-safe cross-validation or a dedicated validation partition.
- Separate ranking performance from probability reliability.
- Build a threshold analysis around explicit business inputs: contact cost, offer cost, contribution margin/customer value, and plausible intervention success rate.
- Keep the test set out of calibration and threshold tuning.

**Acceptance evidence:** documented calibration protocol, reproducible reliability metrics, and a transparent expected-value calculation whose assumptions are explicit.

### Workstream C — Business impact and intervention evaluation

- Define the difference between churn risk, revenue exposure, expected preventable loss, and realized retained revenue.
- If campaign or treatment/outcome data becomes available, design an uplift or treatment-effect evaluation.
- If no intervention data exists, document what data must be collected and avoid presenting a predictive score as an intervention-effect estimate.

**Acceptance evidence:** a documented business decision framework and, only if valid data exists, an appropriately evaluated intervention model.

### Workstream D — Temporal/generalization validation

- Determine whether the dataset has any usable time structure. The standard static Telco snapshot may not support true temporal validation.
- If time-indexed data is unavailable, document this blocker and define the schema/data requirements for future snapshots.
- Consider subgroup performance and stability checks where sample sizes support meaningful interpretation.

**Acceptance evidence:** an explicit validation design, reproducible subgroup/stability results where justified, and no fabricated temporal claims.

### Workstream E — Productionization planning (only if included in the agreed scope)

- Define an inference contract: input schema, validation, output probabilities, model/version metadata, and error behaviour.
- Package preprocessing and model together to prevent training-serving skew.
- Add model persistence/versioning, API tests, reproducible environment management, and basic monitoring design.
- Do not deploy or claim production readiness until the data contract, serving path, operational requirements, and monitoring are actually implemented and tested.

**Acceptance evidence:** tested inference interface and documented deployment/monitoring architecture. A design-only deliverable must be labelled as a design, not a deployed service.

## 8. Suggested Milestone 4 execution sequence

1. Inspect the merged `main` branch and establish a baseline commit.
2. Confirm the official Milestone 4 objective and deliverables with the user.
3. Create a new branch from `main`, e.g. `milestone-4/model-validation-and-business-impact`.
4. Convert the agreed work into small, reviewable tasks.
5. Implement one workstream at a time; keep notebook code and reusable module behaviour consistent.
6. Add unit tests and, where practical, integration tests for each new reusable component.
7. Run `pytest -q` locally and verify GitHub Actions.
8. Execute affected notebooks from a clean kernel and save refreshed outputs only when full execution succeeds.
9. Review the diff for leakage, stale outputs, unsupported claims, generated customer data, and accidental secrets.
10. Open a PR against `main`; merge only after the user reviews and explicitly approves.

## 9. Working rules for the next chat

- Work directly with the connected GitHub repository when requested; do not merely provide hypothetical code if repository edits are authorized.
- Never silently overwrite user work. Fetch current file content and blob SHA before editing an existing file.
- Use a separate branch for implementation; preserve `main` as the stable baseline.
- Do not invent dataset fields, experiment results, CI outcomes, merge status, or deployment status.
- Do not treat notebook outputs as current unless the notebook was executed after the relevant code changes.
- Keep train/validation/test boundaries explicit and prevent data leakage.
- Explain statistical decisions at an intermediate Python/ML level, defining statistical concepts clearly where useful.
- Distinguish what has been implemented, tested, executed, reviewed, merged, and deployed.
- At each milestone checkpoint, provide a concise report of files changed, tests run, results, risks, and next actions.

## 10. Links

- Repository: https://github.com/SamuelDare-programmer/CustomerChurn
- Main branch: https://github.com/SamuelDare-programmer/CustomerChurn/tree/main
- README: https://github.com/SamuelDare-programmer/CustomerChurn/blob/main/README.md
- Primary notebook: https://github.com/SamuelDare-programmer/CustomerChurn/blob/main/eda.ipynb
- Completed PR #1: https://github.com/SamuelDare-programmer/CustomerChurn/pull/1

---

## 11. New-chat handoff prompt

Copy the prompt below into a fresh ChatGPT conversation. Attach or link this handoff document and enable the GitHub connection.

```text
We're continuing my CustomerChurn machine-learning project in a new chat.

Repository:
https://github.com/SamuelDare-programmer/CustomerChurn

Read the attached MILESTONE_4_HANDOFF.md and inspect the current GitHub repository state before proposing changes.

Milestones 1–3 have been completed and merged into main. I have confirmed that the merge commit is on main and the post-merge GitHub Actions CI run is green.

Important working rules:
- Treat main as the stable baseline.
- Create a separate branch for Milestone 4 implementation; do not commit implementation work directly to main.
- Do not repeat completed Milestones 1–3.
- Verify repository files and current code rather than relying only on the handoff.
- Confirm the exact Milestone 4 scope and acceptance criteria with me before broad implementation.
- Keep model evaluation leakage-safe and distinguish ranking, calibration, and causal intervention impact.
- Run tests and report actual results. Never claim notebook execution, CI success, or deployment without verification.

Start by summarizing the verified repository state and proposing a concrete, ordered Milestone 4 task plan. Then wait for my approval before making implementation changes.
```
