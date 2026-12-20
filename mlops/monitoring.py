
from pathlib import Path
from datetime import datetime, timezone
import time

import joblib
import numpy as np
import pandas as pd


# ==================================================
# 1. PROJECT PATHS
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "test_imputed.csv"

ETA_MODEL_PATH = ROOT / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"

LOG_DIR = ROOT / "logs"
REPORT_DIR = ROOT / "reports"

LOG_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


# ==================================================
# 2. MAIN MONITORING FUNCTION
# ==================================================

def main():

    print("=" * 65)
    print("PART E — MODEL MONITORING")
    print("=" * 65)

    print("\nLoading imputed test data and saved models...")

    test_data = pd.read_csv(DATA_PATH)

    eta_model = joblib.load(ETA_MODEL_PATH)
    cancel_model = joblib.load(CANCEL_MODEL_PATH)

    # Raw input features required by both pipelines.
    feature_columns = [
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

    test_data = test_data[feature_columns].copy()

    # Check for missing values before prediction.
    missing_counts = test_data.isnull().sum()
    missing_columns = missing_counts[missing_counts > 0]

    if not missing_columns.empty:
        raise ValueError(
            "Missing values remain in the monitoring data:\n"
            + missing_columns.to_string()
        )

    if len(test_data) == 0:
        raise ValueError("Test dataset is empty.")

    print(f"Test rows available: {len(test_data)}")

    # --------------------------------------------------
    # 3. RUN 200 PREDICTION REQUESTS
    # --------------------------------------------------

    request_count = 200

    latency_records = []
    privacy_safe_logs = []

    print("\nRunning 200 prediction requests...")

    for i in range(request_count):

        row_index = i % len(test_data)

        request_data = test_data.iloc[[row_index]]

        # ETA prediction and latency.
        start_time = time.perf_counter()

        eta_prediction = float(
            eta_model.predict(request_data)[0]
        )

        eta_latency = (
            time.perf_counter() - start_time
        ) * 1000

        # Cancellation prediction and latency.
        start_time = time.perf_counter()

        cancel_probability = float(
            cancel_model.predict_proba(request_data)[0, 1]
        )

        cancel_latency = (
            time.perf_counter() - start_time
        ) * 1000

        latency_records.append({
            "request_number": i + 1,
            "endpoint": "eta",
            "latency_ms": eta_latency,
        })

        latency_records.append({
            "request_number": i + 1,
            "endpoint": "cancel-risk",
            "latency_ms": cancel_latency,
        })

        # Keep only 20 sample requests.
        # Do not store customer IDs or order IDs.
        if i < 20:

            privacy_safe_logs.append({
                "request_number": i + 1,
                "timestamp_utc": datetime.now(
                    timezone.utc
                ).isoformat(),
                "endpoint": "eta",
                "status_code": 200,
                "latency_ms": round(eta_latency, 4),
                "prediction": round(eta_prediction, 4),
            })

            privacy_safe_logs.append({
                "request_number": i + 1,
                "timestamp_utc": datetime.now(
                    timezone.utc
                ).isoformat(),
                "endpoint": "cancel-risk",
                "status_code": 200,
                "latency_ms": round(cancel_latency, 4),
                "prediction": round(cancel_probability, 6),
            })

    # --------------------------------------------------
    # 4. CALCULATE P50, P95 AND P99
    # --------------------------------------------------

    latency_df = pd.DataFrame(latency_records)

    print("\nLATENCY RESULTS")
    print("-" * 65)

    report_lines = [
        "# Part E — Model Monitoring Report",
        "",
        f"Monitoring date (UTC): {datetime.now(timezone.utc).date()}",
        "",
        "## Request summary",
        "",
        f"- Prediction requests: {request_count}",
        f"- Total model predictions: {len(latency_records)}",
        "- Endpoints: ETA and cancellation risk",
        "- Privacy-safe sample logs: 40",
        "- Customer IDs and order IDs excluded.",
        "",
        "## Latency metrics",
        "",
        "| Endpoint | P50 (ms) | P95 (ms) | P99 (ms) |",
        "|---|---:|---:|---:|",
    ]

    for endpoint in ["eta", "cancel-risk"]:

        values = latency_df.loc[
            latency_df["endpoint"] == endpoint,
            "latency_ms"
        ].to_numpy()

        p50 = np.percentile(values, 50)
        p95 = np.percentile(values, 95)
        p99 = np.percentile(values, 99)

        print(f"\n{endpoint.upper()}")
        print(f"P50: {p50:.4f} ms")
        print(f"P95: {p95:.4f} ms")
        print(f"P99: {p99:.4f} ms")

        report_lines.append(
            f"| {endpoint} | {p50:.4f} | "
            f"{p95:.4f} | {p99:.4f} |"
        )

    # --------------------------------------------------
    # 5. PRIVACY DOCUMENTATION
    # --------------------------------------------------

    report_lines.extend([
        "",
        "## Privacy",
        "",
        "Logs contain request numbers, timestamps, endpoint names, "
        "status codes, latency and model predictions.",
        "",
        "Customer IDs and order IDs are excluded.",
        "",
        "## Limitations",
        "",
        "This experiment measures local model prediction latency. "
        "It does not measure full production API or network latency.",
        "",
        "The 200 requests reuse held-out test rows when necessary. "
        "They are not 200 independent real customer requests.",
        "",
        "The monitoring data uses the imputed held-out test dataset.",
    ])

    # --------------------------------------------------
    # 6. SAVE MONITORING LOGS AND REPORT
    # --------------------------------------------------

    logs_df = pd.DataFrame(privacy_safe_logs)

    logs_path = LOG_DIR / "monitoring_logs.csv"
    report_path = REPORT_DIR / "partE_monitoring.md"

    logs_df.to_csv(logs_path, index=False)

    report_path.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("MONITORING COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(f"\nPrivacy-safe logs: {logs_path}")
    print(f"Monitoring report: {report_path}")

    print("\n200 requests completed.")
    print("400 model predictions measured.")


if __name__ == "__main__":
    main()
