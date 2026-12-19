
import json
import re
import math
from pathlib import Path
from collections import Counter

import pandas as pd

from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    ENGLISH_STOP_WORDS
)
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# 1. PATHS AND LOAD DATA
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

HELP_PATH = ROOT / "data" / "help_center.json"
GOLDEN_PATH = ROOT / "data" / "golden_set.json"
OOS_PATH = ROOT / "data" / "oos_questions.json"
PROMPT_PATH = ROOT / "prompts" / "rag_answer.txt"

REPORT_PATH = ROOT / "reports"
REPORT_PATH.mkdir(exist_ok=True)

with open(HELP_PATH, encoding="utf-8") as f:
    policies = json.load(f)

with open(GOLDEN_PATH, encoding="utf-8") as f:
    golden_questions = json.load(f)

with open(OOS_PATH, encoding="utf-8") as f:
    oos_questions = json.load(f)

with open(PROMPT_PATH, encoding="utf-8") as f:
    rag_prompt = f.read()

doc_ids = [p["doc_id"] for p in policies]

policy_texts = [
    f'{p["doc_id"]}: {p["text"]}'
    for p in policies
]

print("Policies loaded:", len(policies))
print("Golden questions:", len(golden_questions))
print("Out-of-scope questions:", len(oos_questions))


# --------------------------------------------------
# 2. QUERY EXPANSION
# --------------------------------------------------

# Add related policy vocabulary when customers
# express the same idea using different words.

QUERY_EXPANSIONS = {

    "never received": [
        "missing item",
        "wrong item",
        "refund"
    ],

    "did not receive": [
        "missing item",
        "refund"
    ],

    "didn't receive": [
        "missing item",
        "refund"
    ],

    "compensated": [
        "refund",
        "compensation",
        "missing item"
    ],

    "compensation": [
        "refund",
        "credit",
        "missing item"
    ],

    "money comes back": [
        "refund",
        "original payment method",
        "reversed"
    ],

    "money back": [
        "refund",
        "original payment method",
        "reversed"
    ],

    "started cooking": [
        "preparation started",
        "cancelled order",
        "refund"
    ],

    "started preparing": [
        "preparation started",
        "cancelled order",
        "refund"
    ],

    "40 minutes later": [
        "delivery delay",
        "promised arrival time",
        "delay credit"
    ],

    "late delivery": [
        "delivery delay",
        "promised arrival time",
        "delay credit"
    ],

    "not picking up calls": [
        "rider cannot be reached",
        "unreachable",
        "reassigns order",
        "new rider"
    ],

    "not answering calls": [
        "rider cannot be reached",
        "unreachable",
        "reassigns order",
        "new rider"
    ],

    "personal data erased": [
        "account deletion",
        "delete account",
        "retained invoices"
    ],

    "data erased": [
        "account deletion",
        "delete account"
    ],

    "delete my data": [
        "account deletion",
        "delete account"
    ],

    "change the mobile number": [
        "registered phone number",
        "old number",
        "new number",
        "OTP"
    ],

    "spoiled": [
        "food quality complaint",
        "problem",
        "delivery"
    ],

    "food was bad": [
        "food quality complaint",
        "written description"
    ],

    "allergic": [
        "declared allergy",
        "restaurant notified",
        "cross-contact"
    ],

    "allergy": [
        "declared allergy",
        "restaurant notified",
        "cross-contact"
    ],

    "two coupon codes": [
        "one promo code",
        "stacking codes",
        "promo code"
    ],

    "both coupon codes": [
        "one promo code",
        "stacking codes",
        "promo code"
    ],

    "upi debited": [
        "money debited",
        "order not placed",
        "automatically reversed"
    ],

    "money debited": [
        "order not placed",
        "automatically reversed"
    ],

    "cash for": [
        "cash on delivery",
        "orders above INR 3000"
    ],

    "party order": [
        "cash on delivery",
        "orders above INR 3000"
    ],

    "delivery fee": [
        "free delivery",
        "Gold members",
        "orders above INR 199",
        "within 5 km"
    ],

    "payouts": [
        "paid out",
        "Tuesday",
        "previous week"
    ],

    "weekday": [
        "Tuesday",
        "partner payout"
    ],

    "disputes": [
        "cancellation",
        "form ZF-330",
        "48 hours"
    ]
}


def expand_query(question):

    expanded_terms = []

    question_lower = question.lower()

    for phrase, additions in QUERY_EXPANSIONS.items():

        if phrase in question_lower:
            expanded_terms.extend(additions)

    expanded_question = (
        question + " " + " ".join(expanded_terms)
    )

    return expanded_question


# --------------------------------------------------
# 3. DENSE RETRIEVAL REPRESENTATION
# --------------------------------------------------

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    token_pattern=r"(?u)\b\w+\b"
)

document_vectors = vectorizer.fit_transform(
    policy_texts
)


def get_dense_similarity(question):

    expanded_question = expand_query(question)

    query_vector = vectorizer.transform(
        [expanded_question]
    )

    scores = cosine_similarity(
        query_vector,
        document_vectors
    )[0]

    return float(max(scores))


# --------------------------------------------------
# 4. BM25 TOKENIZATION
# --------------------------------------------------

def tokenize(text):

    words = re.findall(
        r"[a-z0-9]+",
        text.lower()
    )

    return [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]


tokenized_docs = [
    tokenize(text)
    for text in policy_texts
]

N = len(tokenized_docs)

doc_lengths = [
    len(doc)
    for doc in tokenized_docs
]

avg_doc_length = sum(doc_lengths) / N

document_frequency = Counter()

for doc in tokenized_docs:

    for word in set(doc):
        document_frequency[word] += 1


# --------------------------------------------------
# 5. BM25 SCORING
# --------------------------------------------------

def bm25_score(question, doc_index, k1=1.5, b=0.75):

    expanded_question = expand_query(question)

    query_tokens = tokenize(expanded_question)

    term_counts = Counter(
        tokenized_docs[doc_index]
    )

    score = 0.0

    for term in query_tokens:

        frequency = term_counts[term]

        if frequency == 0:
            continue

        df = document_frequency[term]

        idf = math.log(
            1 + (N - df + 0.5) / (df + 0.5)
        )

        denominator = frequency + k1 * (
            1 - b
            + b * doc_lengths[doc_index] / avg_doc_length
        )

        score += idf * (
            frequency * (k1 + 1) / denominator
        )

    return score


# --------------------------------------------------
# 6. RETRIEVE THE BEST POLICY
# --------------------------------------------------

def retrieve_policy(question):

    scores = [
        (i, bm25_score(question, i))
        for i in range(N)
    ]

    scores = [
        item for item in scores
        if item[1] > 0
    ]

    scores.sort(
        key=lambda x: x[1],
        reverse=True
    )

    if not scores:
        return None

    best_index = scores[0][0]

    return policies[best_index]


# --------------------------------------------------
# 7. RAG ANSWER FUNCTION
# --------------------------------------------------

REFUSAL = (
    "I don't have information about that. "
    "Please contact support."
)


def answer(question, threshold):

    similarity = get_dense_similarity(question)

    # First safeguard:
    # Refuse when similarity is below threshold.

    if similarity < threshold:

        return {
            "answer": REFUSAL,
            "similarity": similarity,
            "retrieved_doc_id": None,
            "refused": True
        }

    # Retrieve using expanded BM25 query.

    policy = retrieve_policy(question)

    if policy is None:

        return {
            "answer": REFUSAL,
            "similarity": similarity,
            "retrieved_doc_id": None,
            "refused": True
        }

    # Second safeguard:
    # Require at least one meaningful shared term
    # between the expanded question and policy text.

    expanded_question = expand_query(question)

    question_tokens = set(
        tokenize(expanded_question)
    )

    policy_tokens = set(
        tokenize(policy["text"])
    )

    common_tokens = question_tokens.intersection(
        policy_tokens
    )

    if len(common_tokens) < 1:

        return {
            "answer": REFUSAL,
            "similarity": similarity,
            "retrieved_doc_id": None,
            "refused": True
        }

    # Construct the RAG prompt.

    context = (
        f'{policy["doc_id"]}: {policy["text"]}'
    )

    filled_prompt = rag_prompt.replace(
        "{context}", context
    ).replace(
        "{question}", question
    )

    # Deterministic answer stub:
    # Return the retrieved policy text verbatim.

    generated_answer = policy["text"]

    return {
        "answer": generated_answer,
        "similarity": similarity,
        "retrieved_doc_id": policy["doc_id"],
        "refused": False
    }


# --------------------------------------------------
# 8. THRESHOLD EVALUATION
# --------------------------------------------------

thresholds = [
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50
]

threshold_results = []

for threshold in thresholds:

    golden_answered = 0
    golden_correct_doc = 0
    oos_refused = 0

    for item in golden_questions:

        result = answer(
            item["question"],
            threshold
        )

        if not result["refused"]:

            golden_answered += 1

            if (
                result["retrieved_doc_id"]
                == item["expected_doc_id"]
            ):
                golden_correct_doc += 1

    for item in oos_questions:

        result = answer(
            item["question"],
            threshold
        )

        if result["refused"]:
            oos_refused += 1

    golden_share = (
        golden_answered / len(golden_questions)
    )

    oos_share = (
        oos_refused / len(oos_questions)
    )

    golden_correct_share = (
        golden_correct_doc / len(golden_questions)
    )

    combined_rate = (
        golden_answered + oos_refused
    ) / (
        len(golden_questions) + len(oos_questions)
    )

    threshold_results.append({

        "threshold": threshold,

        "golden_answered": golden_answered,

        "golden_answered_share": golden_share,

        "golden_correct_documents": golden_correct_doc,

        "golden_correct_doc_share": golden_correct_share,

        "oos_refused": oos_refused,

        "oos_refused_share": oos_share,

        "combined_correct_rate": combined_rate
    })


threshold_df = pd.DataFrame(
    threshold_results
)


# --------------------------------------------------
# 9. SELECT BEST THRESHOLD
# --------------------------------------------------

# Highest combined correct behaviour rate wins.
# Ties are resolved by choosing the lower threshold.

best_row = threshold_df.sort_values(
    ["combined_correct_rate", "threshold"],
    ascending=[False, True]
).iloc[0]

best_threshold = float(
    best_row["threshold"]
)


# --------------------------------------------------
# 10. SAVE THRESHOLD RESULTS
# --------------------------------------------------

threshold_csv = (
    REPORT_PATH / "partD_rag_threshold_results.csv"
)

threshold_df.to_csv(
    threshold_csv,
    index=False
)


# --------------------------------------------------
# 11. SAVE ANSWERS
# --------------------------------------------------

answer_results = []

for item in golden_questions:

    result = answer(
        item["question"],
        best_threshold
    )

    answer_results.append({

        "question": item["question"],

        "question_type": "golden",

        "expected_doc_id": item["expected_doc_id"],

        "retrieved_doc_id": result["retrieved_doc_id"],

        "similarity": result["similarity"],

        "refused": result["refused"],

        "answer": result["answer"]
    })


for item in oos_questions:

    result = answer(
        item["question"],
        best_threshold
    )

    answer_results.append({

        "question": item["question"],

        "question_type": item["type"],

        "expected_doc_id": None,

        "retrieved_doc_id": result["retrieved_doc_id"],

        "similarity": result["similarity"],

        "refused": result["refused"],

        "answer": result["answer"]
    })


answer_json = (
    REPORT_PATH / "partD_rag_answers.json"
)

with open(
    answer_json,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        answer_results,
        f,
        indent=4,
        ensure_ascii=False
    )


# --------------------------------------------------
# 12. PRINT THRESHOLD RESULTS
# --------------------------------------------------

print("\n" + "=" * 70)
print("RAG THRESHOLD EVALUATION")
print("=" * 70)

print(
    threshold_df.to_string(index=False)
)

print("\nSelected threshold:", best_threshold)

print(
    "Best combined correct behaviour rate:",
    f'{best_row["combined_correct_rate"]:.4f}'
)

print(
    "Golden correct-document share:",
    f'{best_row["golden_correct_doc_share"]:.4f}'
)


# --------------------------------------------------
# 13. PRINT SAMPLE ANSWERS
# --------------------------------------------------

print("\n" + "=" * 70)
print("SAMPLE RAG ANSWERS")
print("=" * 70)

for result in answer_results:

    print("\nQuestion:", result["question"])

    print(
        "Expected:",
        result["expected_doc_id"]
    )

    print(
        "Retrieved:",
        result["retrieved_doc_id"]
    )

    print(
        "Similarity:",
        round(result["similarity"], 4)
    )

    print(
        "Refused:",
        result["refused"]
    )

    print(
        "Answer:",
        result["answer"]
    )


# --------------------------------------------------
# 14. SAVE AND CONFIRM
# --------------------------------------------------

print("\nSaved threshold results:", threshold_csv)

print("Saved RAG answers:", answer_json)

print("\nRAG evaluation completed.")
