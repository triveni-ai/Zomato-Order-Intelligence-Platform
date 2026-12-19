
import json
import shutil
from pathlib import Path

import chromadb
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "help_center.json"
CHROMA_PATH = ROOT / "chroma_db"

COLLECTION_NAME = "zomato_help_center"


# --------------------------------------------------
# 2. LOAD HELP-CENTRE DOCUMENTS
# --------------------------------------------------

with open(DATA_PATH, "r", encoding="utf-8") as file:
    documents = json.load(file)

print("Number of policy documents:", len(documents))

assert len(documents) == 18, "Expected exactly 18 policy documents."


# --------------------------------------------------
# 3. PREPARE DOCUMENT TEXT
# --------------------------------------------------

doc_ids = []
indexed_texts = []
policy_texts = []
categories = []

for document in documents:

    doc_id = document["doc_id"]
    policy_text = document["text"]

    # Include policy ID in the indexed text.
    indexed_text = f"{doc_id}: {policy_text}"

    doc_ids.append(doc_id)
    policy_texts.append(policy_text)
    indexed_texts.append(indexed_text)

    # Extract two letters after ZPOL-
    category = doc_id.split("-")[1]

    categories.append(category)


# --------------------------------------------------
# 4. DOCUMENT LENGTH AUDIT
# --------------------------------------------------

longest_policy = max(len(text) for text in policy_texts)
longest_indexed = max(len(text) for text in indexed_texts)

print("\nDOCUMENT LENGTH AUDIT")
print("Longest policy text:", longest_policy)
print("Longest indexed text:", longest_indexed)

# Chunk size is 300 characters.
CHUNK_SIZE = 300

chunks = []

for doc_id, text in zip(doc_ids, indexed_texts):

    # Every document is shorter than 300 characters.
    assert len(text) <= CHUNK_SIZE

    chunks.append(text)

print("Chunk size:", CHUNK_SIZE)
print("Number of chunks:", len(chunks))
print("All documents remain single chunks:", len(chunks) == 18)


# --------------------------------------------------
# 5. CREATE TF-IDF EMBEDDINGS
# --------------------------------------------------

# Fallback embedding approach:
# TF-IDF vectors represent documents numerically.
# This avoids downloading a large sentence-transformer model.

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    token_pattern=r"(?u)\b\w+\b"
)

embeddings = vectorizer.fit_transform(indexed_texts).toarray()

# Normalize every document vector to unit length.
embeddings = normalize(embeddings, norm="l2")

embedding_dimension = embeddings.shape[1]

print("\nEMBEDDING AUDIT")
print("Embedding shape:", embeddings.shape)
print("Embedding dimension:", embedding_dimension)

assert embeddings.shape[0] == 18
assert embedding_dimension > 0

vector_norms = np.linalg.norm(embeddings, axis=1)

assert np.allclose(vector_norms, 1.0, atol=1e-6)

print("All embeddings have unit length: PASSED")


# --------------------------------------------------
# 6. CREATE PERSISTENT CHROMADB INDEX
# --------------------------------------------------

# Rebuild the index from scratch each time.
if CHROMA_PATH.exists():
    shutil.rmtree(CHROMA_PATH)

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = client.create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)

collection.add(
    ids=doc_ids,
    documents=indexed_texts,
    embeddings=embeddings.tolist(),
    metadatas=[
        {"category": category}
        for category in categories
    ]
)

print("\nCHROMADB INDEX")
print("Collection name:", collection.name)
print("Collection count:", collection.count())


# --------------------------------------------------
# 7. METADATA-FILTERED QUERY
# --------------------------------------------------

# Demonstrate searching only refund policies.

refund_query = "When will I receive my refund?"

query_embedding = vectorizer.transform(
    [refund_query]
).toarray()

query_embedding = normalize(
    query_embedding,
    norm="l2"
)

results = collection.query(
    query_embeddings=query_embedding.tolist(),
    n_results=3,
    where={"category": "RF"}
)

print("\nREFUND-ONLY SEARCH RESULTS")

for doc_id, text, distance in zip(
    results["ids"][0],
    results["documents"][0],
    results["distances"][0]
):

    similarity = 1 - distance

    print("\nPolicy ID:", doc_id)
    print("Document:", text)
    print("Cosine distance:", round(distance, 4))
    print("Cosine similarity:", round(similarity, 4))


# --------------------------------------------------
# 8. FINAL VERIFICATION
# --------------------------------------------------

assert collection.count() == 18

print("\n========================================")
print("HELP-CENTRE INDEX BUILD COMPLETED")
print("========================================")
