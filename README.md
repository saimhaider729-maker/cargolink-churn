# CargoLink Logistics — Churn Risk Scoring Service

Early-warning churn risk scoring service for CargoLink Logistics to flag freight accounts likely to stop booking.

> **Synthetic Data Notice:** CargoLink Logistics does not yet have clean historical booking data. Every row in `data/raw/cargolink_accounts.csv` and `data/processed/` is synthetically generated (`seed=42`) to prototype and evaluate the pipeline before collecting real data.

## Project Structure

```text
cargolink-churn/
├── data/
│   ├── raw/
│   │   └── cargolink_accounts.csv
│   └── processed/
│       ├── train.csv
│       └── test.csv
├── src/
│   ├── __init__.py
│   ├── generate_data.py
│   ├── split_data.py
│   └── baselineLeakage.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Data Dictionary

`data/raw/cargolink_accounts.csv` contains **2,000** synthetic freight accounts across **12** columns:

| Column | Type | Description |
| :--- | :--- | :--- |
| `account_id` | `string` | Unique account ID (`CL-10000` to `CL-11999`). |
| `tenure_months` | `float` | Months since account onboarding (`1.0` to `72.0`). |
| `contract_type` | `string` | Agreement tier: `spot`, `monthly_retainer`, or `annual_contract`. |
| `region` | `string` | Operating region (`north`, `central`, `south`, `east`, `west`). |
| `active_lanes` | `int` | Count of active shipping lanes (`1` to `25`). |
| `monthly_bookings` | `float` | Average shipments booked per month (`0.5` to `80.0`). |
| `monthly_revenue` | `float` | Estimated monthly revenue (`monthly_bookings` multiplied by average shipment value). |
| `days_since_last_booking` | `int` | Days since the most recent booking (`0` to `180`). |
| `support_tickets_90d` | `int` | Support tickets opened in the last 90 days. |
| `on_time_delivery_rate` | `float` | Share of shipments delivered on time (`0.550` to `0.999`). |
| `overdue_invoice_days` | `int` | Days past due on unpaid invoices (`0` to `90`). |
| `churned` | `int` | Target label (`1` = churned, `0` = active). |

## Generation Logic

- **Account & activity features:** Sampled with `numpy.random.default_rng(42)` using Gamma, Lognormal, Exponential, Poisson, and Normal distributions conditioned on contract tier and booking volume.
- **Churn label:** Computed from a linear log-odds rule over recency, support tickets, booking volume, on-time delivery rate, overdue invoices, and contract type, plus Gaussian noise (`N(0, 0.55)`) passed through a sigmoid to sample binary `churned` values.
- **Train/test split:** Stratified 80/20 split (`1,600` train, `400` test) with `random_state=42`.

## Baseline Model & Data Leakage Experiment

`src/baselineLeakage.py` evaluates a Logistic Regression classifier across three stages:

| Experiment | Accuracy | Precision | Recall | ROC_AUC |
| :--- | :--- | :--- | :--- | :--- |
| 1. Baseline (Clean Test Set) | 0.7050 | 0.6667 | 0.3143 | 0.6943 |
| 2. With Leaky Feature (`cancellation_reason`) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 3. Fixed Pipeline (5-Fold Stratified CV) | 0.7081 | 0.6449 | 0.3690 | 0.7304 |

### What Happened and How It Was Fixed

- **The leak:** Adding `cancellation_reason` (populated with cancellation reasons when `churned == 1` and `"active_account"` when `churned == 0`) leaked post-outcome target information into the features, inflating every metric to `1.0000`. In production before churn happens, that column is either unavailable or trivially reveals the label.
- **The fix:** Removed `cancellation_reason` and wrapped `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`, and `LogisticRegression` inside a `scikit-learn` `Pipeline` evaluated with `StratifiedKFold(n_splits=5)` so preprocessing fits strictly inside each training fold.

## How to Reproduce

All files are generated deterministically using `seed=42`. Run these commands from the repository root:

1. **Clone the repository and set up the environment:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/cargolink-churn.git
   cd cargolink-churn
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Generate the synthetic dataset (`2,000` rows, `12` columns) at `data/raw/cargolink_accounts.csv`:**
   ```bash
   python src/generate_data.py
   ```

3. **Create the reproducible 80/20 train/test split (`data/processed/train.csv` and `data/processed/test.csv`):**
   ```bash
   python src/split_data.py
   ```

4. **Run the baseline, data leakage demonstration, and cross-validated pipeline:**
   ```bash
   python src/baselineLeakage.py
   ```