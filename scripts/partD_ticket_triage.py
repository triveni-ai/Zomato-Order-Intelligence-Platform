
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# ==================================================
# 1. PROJECT PATHS AND SETTINGS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "tickets.csv"
ZERO_SHOT_PATH = ROOT / "prompts" / "triage_zero_shot.txt"
FEW_SHOT_PATH = ROOT / "prompts" / "triage_few_shot.txt"

REPORT_PATH = ROOT / "reports" / "partD_triage_results.json"

ALLOWED_LABELS = [
    "order_status",
    "cancellation",
    "refund",
    "payment",
    "delivery_issue",
    "food_quality",
]

LABEL_MAPPING = {
    "wrong_item": "food_quality",
    "payment_failure": "payment",
    "refund": "refund",
    "delivery_delay": "delivery_issue",
    "food_quality": "food_quality",
}

# ==================================================
# 2. LOAD PROMPTS
# ==================================================

zero_shot_prompt = ZERO_SHOT_PATH.read_text(encoding="utf-8")
few_shot_prompt = FEW_SHOT_PATH.read_text(encoding="utf-8")

print("Prompts loaded successfully.")

# ==================================================
# 3. LOAD AND PREPARE DATA
# ==================================================

tickets = pd.read_csv(DATA_PATH)

print("\nOriginal dataset shape:", tickets.shape)

tickets["mapped_category"] = tickets["category"].map(
    LABEL_MAPPING
)

eligible = tickets.dropna(
    subset=["mapped_category"]
).copy()

print("Eligible tickets:", len(eligible))
print(
    "Excluded account tickets:",
    len(tickets) - len(eligible)
)

# ==================================================
# 4. FEW-SHOT EXAMPLE OVERLAP CHECK
# ==================================================

few_shot_examples = [
    "My order is confirmed, but I cannot see its current tracking status.",
    "I want to cancel my food order because I selected the wrong restaurant.",
    "My cancelled order has not been refunded yet. When will I receive my money?",
    "My UPI payment failed, but the amount was deducted from my bank account.",
    "My delivery is very late, and the delivery partner is not responding.",
    "The food arrived cold, and one item was missing from my order.",
]

evaluation = eligible.sample(
    n=100,
    random_state=42
).copy()

evaluation_texts = set(
    evaluation["text"]
    .astype(str)
    .str.strip()
    .str.lower()
)

for example in few_shot_examples:
    assert example.strip().lower() not in evaluation_texts, (
        "Few-shot example overlaps with evaluation data."
    )

print("\nFew-shot/evaluation overlap check: PASSED")

# ==================================================
# 5. DETERMINISTIC RULE-BASED CLASSIFIER
# ==================================================

def classify_ticket(text, prompt):
    """
    Lightweight deterministic rule-based classifier.

    This is a permitted fallback, NOT an LLM.

    The prompt parameter is retained to maintain the
    same function interface for both experiments.
    """

    text = str(text).lower().strip()

    rules = [
        (
            "refund",
            [
                "refund",
                "reimbursement",
                "money back",
                "refunded",
            ],
        ),

        (
            "payment",
            [
                "payment",
                "upi",
                "card declined",
                "charged two times",
                "amount debited",
                "money was deducted",
                "wallet balance deducted",
                "amount was deducted",
                "payment failed",
            ],
        ),

        (
            "cancellation",
            [
                "cancel my order",
                "cancel the order",
                "cancellation",
            ],
        ),

        (
            "delivery_issue",
            [
                "delivery",
                "delivery partner",
                "very late",
                "arrived after",
                "still waiting",
                "time keeps increasing",
                "rider has not reached",
                "rider has not arrived",
            ],
        ),

        (
            "food_quality",
            [
                "wrong order",
                "different dish",
                "missing item",
                "items are missing",
                "missing from my bag",
                "half of the items",
                "someone else's food",
                "hair in my food",
                "found a hair",
                "cold",
                "stale",
                "undercooked",
                "soggy",
                "poor quality",
                "tasted bad",
                "smelled off",
                "oily",
            ],
        ),

        (
            "order_status",
            [
                "track my order",
                "order status",
                "where is my order",
                "order confirmed",
            ],
        ),
    ]

    for label, keywords in rules:

        if any(keyword in text for keyword in keywords):

            return json.dumps({
                "category": label
            })

    return "UNCLASSIFIED"


# ==================================================
# 6. JSON OUTPUT VALIDATION
# ==================================================

def parse_prediction(output):
    """
    Parse the classifier output and verify that
    the category belongs to the allowed labels.
    """

    try:

        result = json.loads(output)

        if not isinstance(result, dict):
            return None

        label = result.get("category")

        if not isinstance(label, str):
            return None

        if label not in ALLOWED_LABELS:
            return None

        return label

    except (json.JSONDecodeError, TypeError):
        return None


# ==================================================
# 7. EVALUATION FUNCTION
# ==================================================

def evaluate_prompt(prompt, prompt_name):

    predictions = []
    invalid_count = 0

    y_true = evaluation["mapped_category"].tolist()

    # Generate predictions for all 100 tickets
    for text in evaluation["text"]:

        output = classify_ticket(text, prompt)

        prediction = parse_prediction(output)

        if prediction is None:

            invalid_count += 1
            prediction = "invalid"

        predictions.append(prediction)

    # ------------------------------------------------
    # OVERALL METRICS
    # ------------------------------------------------

    # Invalid predictions count as incorrect.
    accuracy = accuracy_score(
        y_true,
        predictions
    )

    invalid_rate = (
        invalid_count / len(evaluation)
    )

    # ------------------------------------------------
    # PER-CLASS PRECISION AND RECALL
    # ------------------------------------------------

    report = classification_report(
        y_true,
        predictions,
        labels=ALLOWED_LABELS,
        output_dict=True,
        zero_division=0
    )

    # ------------------------------------------------
    # CONFUSION MATRIX
    # ------------------------------------------------

    # Required six-category confusion matrix.
    # Invalid outputs are reported separately.
    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=ALLOWED_LABELS
    )

    print("\n" + "=" * 65)
    print(prompt_name)
    print("=" * 65)

    print("Total evaluation tickets:", len(evaluation))
    print("Valid predictions:", len(evaluation) - invalid_count)
    print("Invalid predictions:", invalid_count)

    print("Accuracy:", round(accuracy, 4))
    print("Invalid rate:", round(invalid_rate, 4))

    print("\nPer-class precision and recall:")

    for label in ALLOWED_LABELS:

        print(
            f"{label:18}",
            "| Precision:",
            round(report[label]["precision"], 4),
            "| Recall:",
            round(report[label]["recall"], 4)
        )

    print("\nSix-category confusion matrix:")

    print(
        pd.DataFrame(
            matrix,
            index=ALLOWED_LABELS,
            columns=ALLOWED_LABELS
        )
    )

    print(
        "\nNote: Invalid predictions are not displayed "
        "in the 6x6 matrix. They count as incorrect "
        "for accuracy and class recall."
    )

    # ------------------------------------------------
    # RETURN RESULTS
    # ------------------------------------------------

    return {
        "prompt": prompt_name,

        "total_tickets": len(evaluation),

        "valid_predictions": (
            len(evaluation) - invalid_count
        ),

        "invalid_count": invalid_count,

        "accuracy": float(accuracy),

        "invalid_rate": float(invalid_rate),

        "classification_report": report,

        "confusion_matrix": matrix.tolist(),
    }


# ==================================================
# 8. RUN ZERO-SHOT AND FEW-SHOT EXPERIMENTS
# ==================================================

zero_results = evaluate_prompt(
    zero_shot_prompt,
    "Zero-shot"
)

few_results = evaluate_prompt(
    few_shot_prompt,
    "Few-shot"
)


# ==================================================
# 9. COMPARE EXPERIMENTS
# ==================================================

print("\n" + "=" * 65)
print("ZERO-SHOT VS FEW-SHOT COMPARISON")
print("=" * 65)

print(
    "Zero-shot accuracy:",
    round(zero_results["accuracy"], 4)
)

print(
    "Few-shot accuracy:",
    round(few_results["accuracy"], 4)
)

print(
    "Zero-shot invalid rate:",
    round(zero_results["invalid_rate"], 4)
)

print(
    "Few-shot invalid rate:",
    round(few_results["invalid_rate"], 4)
)

print(
    "\nNote: Both conditions use the same deterministic "
    "classifier. Equal results do not demonstrate "
    "a few-shot prompting improvement."
)


# ==================================================
# 10. SAVE RESULTS
# ==================================================

results = {

    "method": (
        "Deterministic rule-based stub; "
        "not a language model"
    ),

    "original_ticket_count": len(tickets),

    "eligible_ticket_count": len(eligible),

    "excluded_account_count": (
        len(tickets) - len(eligible)
    ),

    "evaluation_sample_size": len(evaluation),

    "random_state": 42,

    "label_mapping": LABEL_MAPPING,

    "zero_shot": zero_results,

    "few_shot": few_results,

}

REPORT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        results,
        file,
        indent=4
    )

print("\nResults saved to:")
print(REPORT_PATH)

print("\nTicket triage evaluation completed successfully.")
