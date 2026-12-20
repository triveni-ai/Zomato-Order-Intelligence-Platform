
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "test.csv"
REPORT_PATH = ROOT / "reports" / "partE_privacy_audit.md"

df = pd.read_csv(DATA_PATH)

# Classify every dataset column by its purpose and privacy risk.
classifications = {
    "order_id": ("Direct transaction identifier", "High", "Exclude from model features and external logs"),
    "customer_id": ("Customer identifier", "High", "Pseudonymise; restrict access; do not expose in logs"),
    "restaurant_id": ("Restaurant identifier", "Medium", "Use only when required for prediction; restrict access"),
    "order_ts": ("Order timestamp", "Medium", "Retain only required time features; avoid exposing exact timestamps"),
    "city": ("Coarse location", "Medium", "Use for model analysis; audit group performance"),
    "items": ("Order quantity", "Low", "Use for prediction; aggregate for reporting"),
    "order_value_inr": ("Financial transaction attribute", "Medium", "Restrict access; use only for approved modelling"),
    "distance_km": ("Delivery distance", "Medium", "Use for delivery prediction; avoid precise location inference"),
    "prep_time_min": ("Operational attribute", "Low", "Use only where available at prediction time"),
    "rider_load": ("Operational attribute", "Medium", "Use only where available and necessary"),
    "weather": ("Environmental attribute", "Low", "Use for prediction and drift monitoring"),
    "payment_mode": ("Payment category", "Medium", "Do not store payment credentials; use category only"),
    "promo_used": ("Promotion indicator", "Low", "Use for approved analysis"),
    "delivery_time_min": ("Target variable", "Low", "Use as ETA training target; never as an input to ETA prediction"),
    "cancelled": ("Target variable", "Low", "Use as cancellation training target; exclude from prediction inputs"),
    "refund_issued": ("Outcome attribute", "Medium", "Exclude from prediction-time features unless explicitly justified"),
}

missing_columns = set(df.columns) - set(classifications)
if missing_columns:
    raise ValueError(f"Unclassified columns found: {sorted(missing_columns)}")

rows = []
for column in df.columns:
    purpose, risk, handling = classifications[column]
    rows.append({
        "Column": column,
        "Purpose": purpose,
        "Privacy risk": risk,
        "Recommended handling": handling
    })

report = [
    "# Part E — Privacy and Data Handling Audit",
    "",
    f"- Dataset audited: `data/test.csv`",
    f"- Rows inspected: {len(df)}",
    f"- Columns classified: {len(df.columns)}",
    "- Scope: data minimisation, identifier handling, and safe prediction logging.",
    "",
    "## Column-by-column audit",
    "",
    "| Column | Purpose | Privacy risk | Recommended handling |",
    "|---|---|---|---|",
]

for row in rows:
    report.append(
        f"| {row['Column']} | {row['Purpose']} | "
        f"{row['Privacy risk']} | {row['Recommended handling']} |"
    )

report += [
    "",
    "## Privacy controls",
    "",
    "1. Do not include customer IDs or order IDs in monitoring logs.",
    "2. Do not log names, phone numbers, email addresses, addresses, or payment credentials.",
    "3. Keep raw datasets and model files within access-controlled project storage.",
    "4. Use only the minimum fields required by each prediction endpoint.",
    "5. Restrict access to customer-level records and use aggregated reporting wherever possible.",
    "6. Define a retention period and delete records when they are no longer required.",
    "7. Review access and data handling before any production deployment.",
    "",
    "## Limitations",
    "",
    "This is a project-level data classification review, not a legal compliance certification.",
    "The dataset schema does not establish whether consent, lawful basis, or retention requirements have been met.",
    "The project does not contain payment credentials in the listed columns.",
    "",
    "## Audit result",
    "",
    f"PASS — all {len(df.columns)} dataset columns were classified.",
]

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

print("=" * 65)
print("PART E — PRIVACY AUDIT")
print("=" * 65)
print(f"Rows inspected: {len(df)}")
print(f"Columns classified: {len(df.columns)}")
print("Unclassified columns: 0")
print("Privacy report saved:", REPORT_PATH)
print("PRIVACY AUDIT COMPLETED SUCCESSFULLY")
