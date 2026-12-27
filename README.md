# Fraud Detection System for a Digital Payments Platform

A single Jupyter / Google Colab notebook that cleans a transactions table, compares fraud models fairly on a rare class (about 1.7% fraud), chooses a flagging threshold from the cost of errors, and packages the tuned model as a scoring function that returns a risk score and an action (**APPROVE**, **REVIEW** or **BLOCK**).

> The data is simulated for this project. No real payment platform supplied it and no real transaction is in it.

## Project structure

```
fraud_project/
├── data/
│   └── transactions_project.csv     # 20,060 rows, one per transaction
├── fraud_detection_project.ipynb    # the whole project
└── README.md
```

## How to run

**Google Colab (recommended)**
1. Open `fraud_detection_project.ipynb` in Colab.
2. Upload `transactions_project.csv`:
   - **Session files:** upload it and set `DATA_PATH = "transactions_project.csv"` in the setup cell.
   - **Google Drive:** put it in `fraud_project/data/`, uncomment the `drive.mount(...)` lines in the setup cell and point `DATA_PATH` to the file.
3. Run **Runtime → Restart and run all**. The whole notebook takes about two minutes.

**Locally**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
cd fraud_project
jupyter notebook fraud_detection_project.ipynb
```
`DATA_PATH` defaults to `data/transactions_project.csv`, which matches the layout above.

**Tested with:** pandas 3.0.5 and scikit-learn 1.9.1 (the brief also verifies pandas 2.2.3 and scikit-learn 1.6.1).

## Notebook layout

| Section | What it does |
|---|---|
| **0. Setup** | Imports, pinned constants (`SEED = 42`, `COST_FN = 200`, `COST_FP = 5`, `CAT_COLS`) and helper functions for metrics, preprocessing, pipelines and oversampling |
| **Task 1 · Explore and clean** | Removes duplicates, standardises category labels, removes impossible rows, fills gaps with the median, adds `amount_ratio`, explores fraud rates, draws charts |
| **Task 2 · Pipeline, split and imbalance** | Stratified 75/25 split; Logistic Regression plain, class-weighted and oversampled; a deliberate leakage test |
| **Task 3 · Ensembles and cross-validation** | Random Forest and Gradient Boosting; 5-fold stratified CV on PR-AUC |
| **Task 4 · Tuning and cost-based threshold** | Grid search on the Random Forest; threshold picked from out-of-fold training probabilities by total cost |
| **Task 5 · Isolation Forest, importance, scoring** | Unsupervised baseline, top features, `score_transaction(txn)`, action counts on the test set |

Each Task ends with a `results_n` dictionary built only from computed variables, followed by its written answers (Answer 1.5 to 5.6).

## Method

- **Cleaning order:** duplicates → category labels (strip and title case) → impossible rows (`amount_usd <= 0` or `account_age_days < 0`) → count missing → fill with the median.
- **Features:** 14 numeric columns, including the engineered `amount_ratio = amount_usd / avg_amount_30d`, plus 3 categorical columns. Inside a `Pipeline`, the numeric columns go through `StandardScaler` and the categorical ones through `OneHotEncoder`, which gives 28 model inputs.
- **No leakage:** the data is split first. Resampling happens only on the training set, and the threshold is chosen without touching the test set.
- **Models:** scikit-learn only. Logistic Regression, Random Forest, Gradient Boosting and Isolation Forest.
- **Metrics:** Accuracy, Precision and Recall at the threshold, plus PR-AUC (`average_precision_score`) and ROC-AUC.
- **Decision rule:** risk ≥ 0.60 → BLOCK; otherwise risk ≥ the cost-optimal threshold → REVIEW; otherwise APPROVE.

## Key results (test set)

| Model | Precision | Recall | PR-AUC | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression (plain) | 0.667 | 0.120 | 0.277 | 0.886 |
| Logistic Regression (balanced) | 0.081 | 0.795 | 0.184 | 0.888 |
| Random Forest | 0.168 | 0.578 | 0.465 | 0.899 |
| Gradient Boosting | 0.714 | 0.422 | 0.433 | 0.885 |
| **Tuned Random Forest** (depth 14, leaf 20) | 0.244 | 0.578 | **0.496** | **0.901** |
| Isolation Forest (unsupervised) | – | – | 0.066 | 0.784 |

- **Best model by cross-validated PR-AUC:** Random Forest (0.456 ± 0.043). After tuning it reaches 0.502.
- **Cost-optimal threshold:** 0.28. Each missed fraud costs $200 and each review costs $5.

| Threshold | TN | FP | FN | TP | Precision | Recall | Total cost |
|---|---|---|---|---|---|---|---|
| 0.50 | 4,765 | 149 | 35 | 48 | 0.244 | 0.578 | $7,745 |
| **0.28** | 4,419 | 495 | 22 | 61 | 0.110 | 0.735 | **$6,875** |

- **Top features:** `amount_ratio` (0.260), `amount_usd` (0.162), `hour` (0.091).
- **Actions on the 4,997 test transactions:** APPROVE 4,441 (22 frauds), REVIEW 450 (18 frauds), BLOCK 106 (43 frauds).

## Using the scoring function

```python
risk, action = score_transaction({
    "hour": 15, "day_of_week": 5, "amount_usd": 850.0, "merchant_category": "Electronics",
    "payment_method": "Card", "device_type": "Desktop", "is_new_device": 1,
    "account_age_days": 300, "txns_last_24h": 2, "avg_amount_30d": 110.0,
    "failed_logins_24h": 1, "distance_from_home_km": 3800.0, "is_international": 1,
    "country_mismatch": 1, "ip_risk_score": 55, "is_first_time_merchant": 1,
})
# -> (88.6, 'BLOCK')
```

The function adds `amount_ratio` itself, puts the columns in the same order as the training data, and reuses the tuned model from Task 4 without refitting it.

## Limitations

- It is trained on simulated data with fixed costs of $200 and $5. The threshold has to be recalculated if those costs change.
- About a quarter of the test frauds (22 of 83) still fall into APPROVE.
- Feature importances show what the model relies on, not what causes fraud.
- Fraud patterns drift, so the model needs regular retraining on recent labelled data.
