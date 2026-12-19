
import json
import re
from pathlib import Path
from collections import Counter
import math

import chromadb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# 1. PATHS AND DATA
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

HELP_PATH = ROOT / "data" / "help_center.json"
GOLDEN_PATH = ROOT / "data" / "golden_set.json"
DB_PATH = ROOT / "chroma_db"
REPORT_PATH = ROOT / "reports"

REPORT_PATH.mkdir(exist_ok=True)

with open(HELP_PATH, "r", encoding="utf-8") as f:
    policies = json.load(f)

with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
    golden_questions = json.load(f)

doc_ids = [doc["doc_id"] for doc in policies]
indexed_texts = [
    f'{doc["doc_id"]}: {doc["text"]}'
    for doc in policies
]

print("Policy documents:", len(policies))
print("Golden questions:", len(golden_questions))


# --------------------------------------------------
# 2. DENSE RETRIEVAL USING PERSISTED CHROMA INDEX
# --------------------------------------------------

# Recreate the same TF-IDF embedding representation
# used when building the persistent index.

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    token_pattern=r"(?u)\b\w+\b"
)

document_vectors = vectorizer.fit_transform(indexed_texts)

client = chromadb.PersistentClient(path=str(DB_PATH))
collection = client.get_collection("zomato_help_center")

assert collection.count() == len(policies), (
    "Chroma collection document count does not match help_center.json"
)

dense_rankings = {}

for item in golden_questions:
    question = item["question"]
    query_vector = vectorizer.transform([question]).toarray()[0]

    result = collection.query(
        query_embeddings=[query_vector.tolist()],
        n_results=min(10, len(policies))
    )

    retrieved_ids = result["ids"][0]
    distances = result["distances"][0]

    # Chroma uses cosine distance:
    # similarity = 1 - distance
    ranking = [
        (doc_id, 1.0 - distance)
        for doc_id, distance in zip(retrieved_ids, distances)
    ]

    dense_rankings[question] = ranking


# --------------------------------------------------
# 3. BM25 RETRIEVAL
# --------------------------------------------------

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


tokenized_docs = [tokenize(text) for text in indexed_texts]

N = len(tokenized_docs)
avg_doc_length = sum(map(len, tokenized_docs)) / N

doc_lengths = [len(doc) for doc in tokenized_docs]

document_frequency = Counter()

for doc in tokenized_docs:
    for word in set(doc):
        document_frequency[word] += 1


def bm25_score(query, doc_index, k1=1.5, b=0.75):
    query_tokens = tokenize(query)
    document = tokenized_docs[doc_index]
    term_counts = Counter(document)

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
            1 - b + b * doc_lengths[doc_index] / avg_doc_length
        )

        score += idf * (
            frequency * (k1 + 1) / denominator
        )

    return score


bm25_rankings = {}

for item in golden_questions:
    question = item["question"]

    scores = [
        (doc_ids[i], bm25_score(question, i))
        for i in range(N)
    ]

    # Only retain documents with positive BM25 scores.
    scores = [item for item in scores if item[1] > 0]

    scores.sort(key=lambda x: x[1], reverse=True)

    bm25_rankings[question] = scores[:10]


# --------------------------------------------------
# 4. HYBRID RETRIEVAL USING RRF
# --------------------------------------------------

RRF_K = 60

hybrid_rankings = {}

for item in golden_questions:
    question = item["question"]

    dense_top10 = dense_rankings[question][:10]
    bm25_top10 = bm25_rankings[question][:10]

    rrf_scores = {}

    for rank, (doc_id, _) in enumerate(dense_top10, start=1):
        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0)
            + 1 / (RRF_K + rank)
        )

    for rank, (doc_id, _) in enumerate(bm25_top10, start=1):
        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0)
            + 1 / (RRF_K + rank)
        )

    hybrid_rankings[question] = sorted(
        rrf_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:10]


# --------------------------------------------------
# 5. CROSS-ENCODER FALLBACK
# --------------------------------------------------

# Cross-encoder model is not installed in this environment.
# Therefore, use the hybrid ranking as the documented
# fallback rather than claiming cross-encoder evaluation.

cross_encoder_rankings = hybrid_rankings


# --------------------------------------------------
# 6. EVALUATION METRICS
# --------------------------------------------------

strategies = {
    "dense": dense_rankings,
    "bm25": bm25_rankings,
    "hybrid": hybrid_rankings,
    "cross_encoder_fallback": cross_encoder_rankings
}

rank_table = []
metrics = {}

for strategy_name, rankings in strategies.items():
    hits_at_3 = 0
    reciprocal_ranks = []

    for item in golden_questions:
        question = item["question"]
        expected = item["expected_doc_id"]

        ranked_ids = [
            doc_id for doc_id, score in rankings[question]
        ]

        rank = (
            ranked_ids.index(expected) + 1
            if expected in ranked_ids
            else None
        )

        if rank is not None and rank <= 3:
            hits_at_3 += 1

        reciprocal_ranks.append(
            1 / rank if rank is not None else 0
        )

        row = next(
            (
                existing for existing in rank_table
                if existing["question"] == question
            ),
            None
        )

        if row is None:
            row = {
                "question": question,
                "expected_doc_id": expected
            }
            rank_table.append(row)

        row[strategy_name] = (
            rank if rank is not None else "miss"
        )

    metrics[strategy_name] = {
        "hit_rate_at_3": hits_at_3 / len(golden_questions),
        "mrr": sum(reciprocal_ranks) / len(golden_questions)
    }


# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

rank_df = pd.DataFrame(rank_table)

rank_csv = REPORT_PATH / "partD_retrieval_rankings.csv"
metrics_json = REPORT_PATH / "partD_retrieval_metrics.json"

rank_df.to_csv(rank_csv, index=False)

with open(metrics_json, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)


# --------------------------------------------------
# 8. PRINT RESULTS
# --------------------------------------------------

print("\n" + "=" * 70)
print("RETRIEVAL RANK TABLE")
print("=" * 70)

print(rank_df.to_string(index=False))

print("\n" + "=" * 70)
print("RETRIEVAL METRICS")
print("=" * 70)

for strategy, values in metrics.items():
    print(f"\n{strategy}")
    print(f"Hit Rate@3: {values['hit_rate_at_3']:.4f}")
    print(f"MRR:        {values['mrr']:.4f}")


# --------------------------------------------------
# 9. IDENTIFY TWO RETRIEVAL FAILURE CASES
# --------------------------------------------------

print("\n" + "=" * 70)
print("RETRIEVAL FAILURE ANALYSIS")
print("=" * 70)

failures = []

for item in golden_questions:
    question = item["question"]
    expected = item["expected_doc_id"]

    hybrid_ids = [
        doc_id for doc_id, score in hybrid_rankings[question]
    ]

    expected_rank = (
        hybrid_ids.index(expected) + 1
        if expected in hybrid_ids
        else None
    )

    if expected_rank is None or expected_rank > 3:
        failures.append((question, expected, expected_rank))

if not failures:
    failures = [
        (
            item["question"],
            item["expected_doc_id"],
            next(
                (
                    i + 1
                    for i, (doc_id, _) in enumerate(
                        hybrid_rankings[item["question"]]
                    )
                    if doc_id == item["expected_doc_id"]
                ),
                None
            )
        )
        for item in golden_questions
    ]

for question, expected, rank in failures[:2]:
    print("\nQuestion:", question)
    print("Expected document:", expected)
    print("Hybrid rank:", rank if rank is not None else "Miss")

print("\nSaved ranking table:", rank_csv)
print("Saved metrics:", metrics_json)
print("\nRetrieval evaluation completed.")
