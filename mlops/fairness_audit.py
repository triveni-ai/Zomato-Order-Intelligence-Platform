
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd


# ==================================================
# PART E — FAIRNESS AUDIT
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "test_imputed.csv"
MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"

REPORT_PATH = ROOT / "reports" / "partE_fairness_report.md"


# These are the raw input fields accepted by the API.
FEATURE_COLUMNS = [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
]


# ==================================================
# 1. FAIRNESS METRICS
# ==================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual).astype(int)
    predicted = np.asarray(predicted).astype(int)

    tp = int(((actual == 1) & (predicted == 1)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0

    prediction_rate = float(predicted.mean())

    return {
        "count": len(actual),
        "actual_cancellations": int(actual.sum()),
        "predicted_cancellations": int(predicted.sum()),
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "fnr": fnr,
        "prediction_rate": prediction_rate,
    }


# ==================================================
# 2. MAIN AUDIT
# ==================================================

def main():

    print("=" * 70)
    print("PART E — CANCELLATION MODEL FAIRNESS AUDIT")
    print("=" * 70)

    print("\nLoading test data and cancellation model...")

    data = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        threshold_config = json.load(file)

    threshold = float(threshold_config["threshold"])

    if "cancelled" not in data.columns:
        raise ValueError("The test data must contain the cancelled target.")

    # Keep only rows with valid target labels.
    data = data.dropna(subset=["cancelled"]).copy()

    # Prepare features without identifiers or target leakage.
    X = data[FEATURE_COLUMNS].copy()
    y = data["cancelled"].astype(int).to_numpy()

    print("Test rows:", len(data))
    print("Decision threshold:", threshold)

    # Predict cancellation probabilities.
    probabilities = model.predict_proba(X)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    data["actual"] = y
    data["predicted"] = predictions

    # --------------------------------------------------
    # 3. SELECT FIVE CITIES
    # --------------------------------------------------

    city_counts = data["city"].value_counts()

    if len(city_counts) < 5:
        raise ValueError(
            f"Only {len(city_counts)} cities found. "
            "The audit requires at least five cities."
        )

    # Use the five cities with the most test observations.
    selected_cities = city_counts.head(5).index.tolist()

    print("\nSelected cities:")
    for city in selected_cities:
        print(f"- {city}: {city_counts[city]} rows")

    # --------------------------------------------------
    # 4. CALCULATE CITY-WISE METRICS
    # --------------------------------------------------

    results = []

    print("\nCITY-WISE FAIRNESS RESULTS")
    print("-" * 70)

    for city in selected_cities:

        group = data[data["city"] == city]

        metrics = calculate_metrics(
            group["actual"],
            group["predicted"]
        )

        metrics["city"] = city
        results.append(metrics)

        print(f"\nCity: {city}")
        print(f"Rows: {metrics['count']}")
        print(
            f"Actual cancellations: "
            f"{metrics['actual_cancellations']}"
        )
        print(
            f"Predicted cancellations: "
            f"{metrics['predicted_cancellations']}"
        )
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"FPR: {metrics['fpr']:.4f}")
        print(f"FNR: {metrics['fnr']:.4f}")
        print(
            f"Prediction rate: "
            f"{metrics['prediction_rate']:.4f}"
        )

    results_df = pd.DataFrame(results)

    # --------------------------------------------------
    # 5. CALCULATE METRIC GAPS
    # --------------------------------------------------

    metric_columns = [
        "precision",
        "recall",
        "fpr",
        "fnr",
        "prediction_rate",
    ]

    gaps = {}

    for metric in metric_columns:
        gaps[metric] = (
            results_df[metric].max()
            - results_df[metric].min()
        )

    print("\nBETWEEN-CITY METRIC GAPS")
    print("-" * 70)

    for metric, gap in gaps.items():
        print(f"{metric}: {gap:.4f}")

    # --------------------------------------------------
    # 6. SAVE FAIRNESS REPORT
    # --------------------------------------------------

    report_lines = [
        "# Part E — Cancellation Model Fairness Audit",
        "",
        "## Method",
        "",
        "The saved cancellation pipeline was evaluated on the "
        "held-out imputed test dataset.",
        "",
        f"- Test rows: {len(data)}",
        f"- Decision threshold: {threshold}",
        "- Groups: Five cities with the largest test samples.",
        "- Target: Actual cancellation indicator.",
        "",
        "## City-wise results",
        "",
        "| City | Rows | Actual cancellations | Predicted cancellations "
        "| Precision | Recall | FPR | FNR | Prediction rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for result in results:
        report_lines.append(
            f"| {result['city']} "
            f"| {result['count']} "
            f"| {result['actual_cancellations']} "
            f"| {result['predicted_cancellations']} "
            f"| {result['precision']:.4f} "
            f"| {result['recall']:.4f} "
            f"| {result['fpr']:.4f} "
            f"| {result['fnr']:.4f} "
            f"| {result['prediction_rate']:.4f} |"
        )

    report_lines.extend([
        "",
        "## Between-city metric gaps",
        "",
        "| Metric | Maximum minus minimum |",
        "|---|---:|",
    ])

    for metric, gap in gaps.items():
        report_lines.append(f"| {metric} | {gap:.4f} |")

    report_lines.extend([
        "",
        "## Interpretation and limitations",
        "",
        "Differences in metrics indicate that model performance "
        "may vary across cities. They do not by themselves prove "
        "unfair treatment or discrimination.",
        "",
        "City sample sizes and cancellation rates may differ. "
        "Small group sizes can make metrics unstable.",
        "",
        "This is a group-level audit, not a causal analysis.",
        "",
        "Human review is recommended before using cancellation "
        "risk predictions for consequential customer decisions.",
        "",
        "No city-specific threshold adjustment was applied.",
    ])

    REPORT_PATH.parent.mkdir(exist_ok=True)

    REPORT_PATH.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("FAIRNESS AUDIT COMPLETED")
    print("=" * 70)

    print("\nReport saved:", REPORT_PATH)


if __name__ == "__main__":
    main()
