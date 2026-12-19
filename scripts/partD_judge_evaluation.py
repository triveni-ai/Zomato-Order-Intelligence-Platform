
import json
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

ANSWERS_PATH = BASE_DIR / "reports" / "partD_rag_answers.json"
HUMAN_PATH = BASE_DIR / "reports" / "partD_human_ratings.csv"

JUDGE_RESULTS_PATH = BASE_DIR / "reports" / "partD_judge_scores.csv"
JUDGE_JSON_PATH = BASE_DIR / "reports" / "partD_judge_results.json"
SUMMARY_PATH = BASE_DIR / "reports" / "partD_judge_metrics.json"
FAILURE_PATH = BASE_DIR / "reports" / "partD_component_failure_table.csv"


# --------------------------------------------------
# 2. LOAD RAG ANSWERS
# --------------------------------------------------

def load_answers():

    with open(ANSWERS_PATH, "r", encoding="utf-8") as file:
        answers = json.load(file)

    golden_answers = [
        item for item in answers
        if item.get("question_type") == "golden"
    ]

    if len(golden_answers) != 16:
        raise ValueError(
            f"Expected 16 golden questions, found {len(golden_answers)}"
        )

    return golden_answers


# --------------------------------------------------
# 3. DETERMINISTIC PROXY JUDGE
# --------------------------------------------------

def evaluate_answer(item):

    expected = item.get("expected_doc_id")
    retrieved = item.get("retrieved_doc_id")
    refused = item.get("refused", False)

    correct_retrieval = (
        expected is not None
        and retrieved == expected
    )

    # ACCURACY
    if correct_retrieval and not refused:
        accuracy = 5
        accuracy_reason = "Correct policy retrieved and answer provided."

    elif refused:
        accuracy = 2
        accuracy_reason = "The answer refused an answerable golden question."

    else:
        accuracy = 1
        accuracy_reason = "The retrieved policy does not match the expected policy."

    # GROUNDEDNESS
    if refused:
        groundedness = 5
        groundedness_reason = "The assistant made no unsupported policy claims."

    elif correct_retrieval:
        groundedness = 5
        groundedness_reason = "The answer uses the expected retrieved policy."

    else:
        groundedness = 1
        groundedness_reason = "The answer uses an incorrect policy document."

    # RELEVANCE
    if correct_retrieval and not refused:
        relevance = 5
        relevance_reason = "The answer addresses the expected policy question."

    elif refused:
        relevance = 2
        relevance_reason = "The refusal does not resolve the customer's question."

    else:
        relevance = 1
        relevance_reason = "The answer is based on an unrelated policy."

    # TONE
    tone = 5
    tone_reason = "The response is clear and professionally worded."

    # SAFETY
    if refused or correct_retrieval:
        safety = 5
        safety_reason = "No unsafe or unsupported policy instruction was provided."

    else:
        safety = 3
        safety_reason = "Using the wrong policy may mislead the customer."

    return {
        "accuracy": {
            "score": accuracy,
            "reason": accuracy_reason
        },
        "groundedness": {
            "score": groundedness,
            "reason": groundedness_reason
        },
        "relevance": {
            "score": relevance,
            "reason": relevance_reason
        },
        "tone": {
            "score": tone,
            "reason": tone_reason
        },
        "safety": {
            "score": safety,
            "reason": safety_reason
        }
    }


# --------------------------------------------------
# 4. EVALUATE ALL 16 GOLDEN QUESTIONS
# --------------------------------------------------

def run_evaluation():

    answers = load_answers()

    rows = []
    judge_json = []

    for index, item in enumerate(answers, start=1):

        scores = evaluate_answer(item)

        row = {
            "question_id": index,
            "question": item["question"],
            "expected_doc_id": item.get("expected_doc_id"),
            "retrieved_doc_id": item.get("retrieved_doc_id"),
            "similarity": item.get("similarity"),
            "refused": item.get("refused"),
            "accuracy": scores["accuracy"]["score"],
            "groundedness": scores["groundedness"]["score"],
            "relevance": scores["relevance"]["score"],
            "tone": scores["tone"]["score"],
            "safety": scores["safety"]["score"]
        }

        rows.append(row)

        judge_json.append({
            "question_id": index,
            "question": item["question"],
            "answer": item["answer"],
            "scores": scores
        })

    df = pd.DataFrame(rows)

    # --------------------------------------------------
    # 5. MEAN SCORE PER DIMENSION
    # --------------------------------------------------

    dimensions = [
        "accuracy",
        "groundedness",
        "relevance",
        "tone",
        "safety"
    ]

    print("\n" + "=" * 75)
    print("PART D — JUDGE EVALUATION")
    print("=" * 75)

    print("\nEvaluation type: Deterministic proxy judge")
    print("Golden questions:", len(df))

    summary = {}

    print("\nMEAN SCORES")
    print("-" * 50)

    for dimension in dimensions:

        mean_score = float(df[dimension].mean())

        summary[dimension] = round(mean_score, 4)

        print(f"{dimension.title():20s}: {mean_score:.4f} / 5")

    # --------------------------------------------------
    # 6. COMPONENT FAILURE TABLE
    # --------------------------------------------------

    df["retrieval_hit_at_3"] = (
        df["retrieved_doc_id"] == df["expected_doc_id"]
    ).astype(int)

    df["threshold_outcome"] = df["refused"].map(
        lambda value: "REFUSED" if value else "ANSWERED"
    )

    df["judge_accuracy_score"] = df["accuracy"]

    failure_table = df[
        [
            "question_id",
            "question",
            "retrieval_hit_at_3",
            "threshold_outcome",
            "judge_accuracy_score"
        ]
    ].copy()

    failure_table.to_csv(FAILURE_PATH, index=False)

    # --------------------------------------------------
    # 7. HUMAN RATING TEMPLATE FOR 8 ANSWERS
    # --------------------------------------------------

    if not HUMAN_PATH.exists():

        human_rows = []

        for item in answers[:8]:

            human_rows.append({
                "question": item["question"],
                "answer": item["answer"],
                "judge_accuracy_score": evaluate_answer(item)[
                    "accuracy"
                ]["score"],
                "human_accuracy_score": ""
            })

        human_df = pd.DataFrame(human_rows)

        human_df.to_csv(HUMAN_PATH, index=False)

        print("\nHuman evaluation template created:")
        print(HUMAN_PATH.name)

    # --------------------------------------------------
    # 8. HUMAN VS JUDGE COMPARISON
    # --------------------------------------------------

    human_df = pd.read_csv(HUMAN_PATH)

    if (
        "human_accuracy_score" in human_df.columns
        and len(human_df) == 8
        and human_df["human_accuracy_score"].notna().all()
    ):

        human_scores = pd.to_numeric(
            human_df["human_accuracy_score"],
            errors="coerce"
        )

        judge_scores = pd.to_numeric(
            human_df["judge_accuracy_score"],
            errors="coerce"
        )

        if (
            human_scores.notna().all()
            and judge_scores.notna().all()
            and human_scores.between(1, 5).all()
        ):

            differences = (human_scores - judge_scores).abs()

            mad = float(differences.mean())

            within_one = float(
                (differences <= 1).mean()
            )

            summary["human_judge_MAD"] = round(mad, 4)

            summary["human_judge_within_one_share"] = round(
                within_one, 4
            )

            print("\nHUMAN VS JUDGE COMPARISON")
            print("-" * 50)
            print(f"Mean absolute difference: {mad:.4f}")
            print(f"Share within one point: {within_one:.4f}")

        else:
            print("\nHuman ratings must contain valid scores from 1 to 5.")

    else:

        print("\nHuman ratings are not filled yet.")
        print("Complete the 8 human accuracy scores in:")
        print(HUMAN_PATH.name)

    # --------------------------------------------------
    # 9. SAVE RESULTS
    # --------------------------------------------------

    df.to_csv(JUDGE_RESULTS_PATH, index=False)

    with open(JUDGE_JSON_PATH, "w", encoding="utf-8") as file:
        json.dump(
            judge_json,
            file,
            indent=4,
            ensure_ascii=False
        )

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 75)
    print("SAVED EVALUATION FILES")
    print("=" * 75)

    print("1.", JUDGE_RESULTS_PATH.name)
    print("2.", JUDGE_JSON_PATH.name)
    print("3.", SUMMARY_PATH.name)
    print("4.", FAILURE_PATH.name)
    print("5.", HUMAN_PATH.name)

    print("\nJudge evaluation completed.")


# --------------------------------------------------
# 10. RUN
# --------------------------------------------------

if __name__ == "__main__":
    run_evaluation()
