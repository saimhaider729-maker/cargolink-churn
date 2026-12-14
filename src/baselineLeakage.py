from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "tenure_months",
    "active_lanes",
    "monthly_bookings",
    "monthly_revenue",
    "days_since_last_booking",
    "support_tickets_90d",
    "on_time_delivery_rate",
    "overdue_invoice_days",
]

CATEGORICAL_FEATURES = ["contract_type", "region"]


def build_pipeline(numeric_cols: list[str], categorical_cols: list[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )


def evaluate_on_test(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, y_prob),
    }


def add_leaky_feature(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    leaky_df = df.copy()
    reasons = ["pricing", "service_delay", "switched_carrier", "closed_business"]
    leaky_df["cancellation_reason"] = np.where(
        leaky_df["churned"] == 1,
        rng.choice(reasons, size=len(leaky_df)),
        "active_account",
    )
    return leaky_df


def main() -> None:
    train_df = pd.read_csv(Path("data/processed/train.csv"))
    test_df = pd.read_csv(Path("data/processed/test.csv"))

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train, y_train = train_df[feature_cols], train_df["churned"]
    X_test, y_test = test_df[feature_cols], test_df["churned"]

    baseline_pipe = build_pipeline(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    baseline_pipe.fit(X_train, y_train)
    baseline_metrics = evaluate_on_test(baseline_pipe, X_test, y_test)

    leaky_train = add_leaky_feature(train_df, seed=42)
    leaky_test = add_leaky_feature(test_df, seed=99)
    leaky_cat_cols = CATEGORICAL_FEATURES + ["cancellation_reason"]
    leaky_cols = NUMERIC_FEATURES + leaky_cat_cols

    leaky_pipe = build_pipeline(NUMERIC_FEATURES, leaky_cat_cols)
    leaky_pipe.fit(leaky_train[leaky_cols], leaky_train["churned"])
    leaky_metrics = evaluate_on_test(leaky_pipe, leaky_test[leaky_cols], leaky_test["churned"])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clean_pipe = build_pipeline(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    cv_results = cross_validate(
        clean_pipe,
        X_train,
        y_train,
        cv=cv,
        scoring=["accuracy", "precision", "recall", "roc_auc"],
    )
    cv_metrics = {
        "Accuracy": cv_results["test_accuracy"].mean(),
        "Precision": cv_results["test_precision"].mean(),
        "Recall": cv_results["test_recall"].mean(),
        "ROC_AUC": cv_results["test_roc_auc"].mean(),
    }

    summary = pd.DataFrame(
        [
            {"Experiment": "1. Baseline (Clean Test Set)", **baseline_metrics},
            {"Experiment": "2. With Leaky Feature (cancellation_reason)", **leaky_metrics},
            {"Experiment": "3. Fixed Pipeline (5-Fold Stratified CV)", **cv_metrics},
        ]
    )

    print("\n=== Task 2: Baseline & Data Leakage Comparison ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()