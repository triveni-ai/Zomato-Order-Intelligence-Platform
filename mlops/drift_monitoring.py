
from pathlib import Path

import numpy as np
import pandas as pd


# ==================================================
# PART E — DATA DRIFT MONITORING USING PSI
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = ROOT / "data" / "train_imputed.csv"
TEST_PATH = ROOT / "data" / "test_imputed.csv"

REPORT_PATH = ROOT / "reports" / "partE_drift_report.md"

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "delivery_time_min",
]

CATEGORICAL_FEATURES = [
    "weather",
]


# ==================================================
# 1. PSI CALCULATION
# ==================================================

def calculate_psi(reference, current, bins=10):

    reference = pd.Series(reference).dropna()
    current = pd.Series(current).dropna()

    if reference.empty or current.empty:
        raise ValueError("PSI cannot be calculated on empty data.")

    # Create bins using training/reference data.
    breakpoints = np.unique(
        np.quantile(
            reference,
            np.linspace(0, 1, bins + 1)
        )
    )

    # Constant-valued features need special handling.
    if len(breakpoints) < 3:
        low = min(reference.min(), current.min()) - 1
        high = max(reference.max(), current.max()) + 1
        breakpoints = np.linspace(low, high, 3)

    else:
        breakpoints[0] = -np.inf
        breakpoints[-1] = np.inf

    reference_counts = pd.cut(
        reference,
        bins=breakpoints,
        include_lowest=True
    ).value_counts(sort=False)

    current_counts = pd.cut(
        current,
        bins=breakpoints,
        include_lowest=True
    ).value_counts(sort=False)

    # Add a small smoothing value to avoid division by zero.
    epsilon = 0.0001

    reference_pct = (
        reference_counts.to_numpy() + epsilon
    ) / (
        len(reference) + epsilon * len(reference_counts)
    )

    current_pct = (
        current_counts.to_numpy() + epsilon
    ) / (
        len(current) + epsilon * len(current_counts)
    )

    psi = np.sum(
        (current_pct - reference_pct)
        * np.log(current_pct / reference_pct)
    )

    return float(psi)


# ==================================================
# 2. DRIFT INTERPRETATION
# ==================================================

def interpret_psi(psi):

    if psi < 0.10:
        return "No significant drift"

    elif psi < 0.20:
        return "Moderate drift"

    else:
        return "Significant drift"


# ==================================================
# 3. MAIN FUNCTION
# ==================================================

def main():

    print("=" * 65)
    print("PART E — DATA DRIFT MONITORING")
    print("=" * 65)

    print("\nLoading training and test data...")

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    print("Training rows:", len(train))
    print("Test rows:", len(test))

    results = []

    # --------------------------------------------------
    # NUMERICAL FEATURES
    # --------------------------------------------------

    print("\nNUMERICAL FEATURE PSI")
    print("-" * 65)

    for feature in NUMERIC_FEATURES:

        psi = calculate_psi(
            train[feature],
            test[feature]
        )

        status = interpret_psi(psi)

        print(
            f"{feature:25s} PSI={psi:.4f} | {status}"
        )

        results.append({
            "feature": feature,
            "feature_type": "Numerical",
            "psi": psi,
            "interpretation": status,
        })

    # --------------------------------------------------
    # CATEGORICAL FEATURES
    # --------------------------------------------------

    print("\nCATEGORICAL FEATURE PSI")
    print("-" * 65)

    for feature in CATEGORICAL_FEATURES:

        train_values = train[feature].fillna("missing").astype(str)
        test_values = test[feature].fillna("missing").astype(str)

        categories = sorted(
            set(train_values.unique())
            | set(test_values.unique())
        )

        train_pct = (
            train_values.value_counts(normalize=True)
            .reindex(categories, fill_value=0)
        )

        test_pct = (
            test_values.value_counts(normalize=True)
            .reindex(categories, fill_value=0)
        )

        epsilon = 0.0001

        train_pct = train_pct + epsilon
        test_pct = test_pct + epsilon

        train_pct = train_pct / train_pct.sum()
        test_pct = test_pct / test_pct.sum()

        psi = float(
            np.sum(
                (test_pct - train_pct)
                * np.log(test_pct / train_pct)
            )
        )

        status = interpret_psi(psi)

        print(
            f"{feature:25s} PSI={psi:.4f} | {status}"
        )

        results.append({
            "feature": feature,
            "feature_type": "Categorical",
            "psi": psi,
            "interpretation": status,
        })

    # --------------------------------------------------
    # DISTANCE SHIFT SENSITIVITY CHECK
    # --------------------------------------------------

    print("\nDISTANCE SHIFT SENSITIVITY CHECK")
    print("-" * 65)

    shifted_test = test.copy()

    # Artificially increase distance by 50%.
    shifted_test["distance_km"] = (
        shifted_test["distance_km"] * 1.5
    )

    shifted_psi = calculate_psi(
        train["distance_km"],
        shifted_test["distance_km"]
    )

    shifted_status = interpret_psi(shifted_psi)

    print(f"Original distance PSI: {results[2]['psi']:.4f}")
    print(f"Shifted distance PSI:  {shifted_psi:.4f}")
    print(f"Shifted interpretation: {shifted_status}")

    sensitivity_passed = shifted_psi > 0.20

    print(
        "Sensitivity check:",
        "PASSED" if sensitivity_passed else "NOT PASSED"
    )

    # --------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    report_lines = [
        "# Part E — Data Drift Monitoring Report",
        "",
        "## Method",
        "",
        "Population Stability Index (PSI) compares feature "
        "distributions between training and held-out test data.",
        "",
        "Training data: `data/train_imputed.csv`",
        "",
        "Comparison data: `data/test_imputed.csv`",
        "",
        "## PSI interpretation",
        "",
        "- PSI below 0.10: No significant drift.",
        "- PSI from 0.10 to below 0.20: Moderate drift.",
        "- PSI 0.20 or above: Significant drift.",
        "",
        "## Results",
        "",
        "| Feature | Type | PSI | Interpretation |",
        "|---|---|---:|---|",
    ]

    for result in results:
        report_lines.append(
            f"| {result['feature']} | "
            f"{result['feature_type']} | "
            f"{result['psi']:.4f} | "
            f"{result['interpretation']} |"
        )

    report_lines.extend([
        "",
        "## Sensitivity check",
        "",
        "The test distance feature was artificially increased "
        "by 50% to verify whether the PSI detector responds "
        "to a distribution shift.",
        "",
        f"- Shifted distance PSI: {shifted_psi:.4f}",
        f"- Interpretation: {shifted_status}",
        f"- PSI above 0.20: {sensitivity_passed}",
        "",
        "This is a synthetic sensitivity test, not evidence "
        "that real production data has drifted.",
        "",
        "## Limitations",
        "",
        "The held-out test dataset is used as a comparison "
        "distribution because production data is unavailable.",
        "",
        "PSI detects changes in feature distributions. It does "
        "not directly measure model accuracy or concept drift.",
    ])

    REPORT_PATH.parent.mkdir(exist_ok=True)

    REPORT_PATH.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("DRIFT MONITORING COMPLETED")
    print("=" * 65)

    print("\nReport saved:", REPORT_PATH)


if __name__ == "__main__":
    main()
