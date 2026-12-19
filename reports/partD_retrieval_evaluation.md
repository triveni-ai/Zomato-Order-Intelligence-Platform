# Part D — Retrieval Evaluation

## 1. Objective

The objective was to compare four document retrieval strategies using 16 golden evaluation questions and their expected policy document IDs.

The four strategies were:

1. Dense retrieval using TF-IDF embeddings and cosine similarity.
2. BM25 keyword-based retrieval.
3. Hybrid retrieval using Reciprocal Rank Fusion (RRF).
4. Cross-encoder fallback using the hybrid ranking because a cross-encoder model was unavailable in the environment.

## 2. Retrieval implementation

The help-center knowledge base contained 18 policy documents.

- Dense retrieval used the same TF-IDF representation and cosine distance configuration as the persisted ChromaDB index.
- BM25 used regular-expression tokenization with the pattern `r"[a-z0-9]+"`.
- BM25 returned only documents with positive scores.
- Hybrid retrieval combined the top 10 dense and top 10 BM25 results using Reciprocal Rank Fusion.
- RRF used k = 60 and the formula:

  `RRF score = 1 / (60 + rank)`

  Scores from both retrieval lists were added for documents appearing in both lists.

- A cross-encoder model was not available. Therefore, the hybrid ranking was reused as a documented fallback. No independent cross-encoder evaluation is claimed.

## 3. Ranking results

The expected document rank for each of the 16 questions was recorded for all four strategies. A result marked `miss` means the expected document was not found in the retrieved top 10.

The complete ranking table is saved in:

`reports/partD_retrieval_rankings.csv`

## 4. Evaluation metrics

| Strategy | Hit Rate@3 | MRR |
|---|---:|---:|
| Dense | 0.7500 | 0.5495 |
| BM25 | 0.7500 | 0.6224 |
| Hybrid | 0.7500 | 0.5599 |
| Cross-encoder fallback | 0.7500 | 0.5599 |

Hit Rate@3 measures the proportion of questions for which the expected document appears in the first three results.

MRR (Mean Reciprocal Rank) rewards retrieval strategies that rank the expected document closer to the first position.

All strategies achieved a Hit Rate@3 of 75%, retrieving the expected policy within the top three for 12 out of 16 questions.

BM25 achieved the highest MRR of 0.6224. This indicates that it ranked the expected documents closer to the top on average for this evaluation set.

## 5. Failure analysis

### Failure 1: Missing-item compensation

Question: "I never received the paneer roll I paid for, can I get compensated?"

Expected document: `ZPOL-RF-01`

Hybrid rank: 8

The question uses terms such as "never received" and "compensated", while the policy uses terms such as "wrong or missing items" and "refunds". This vocabulary mismatch reduced the retrieval rank.

### Failure 2: Delivery partner not answering calls

Question: "The delivery partner is not picking up calls"

Expected document: `ZPOL-DL-02`

Hybrid result: Miss

The customer describes the rider as not picking up calls, whereas the policy describes the rider as being unreachable for 10 minutes. The difference in wording makes retrieval more difficult.

Other observed misses involved account deletion and food-quality complaints, which also indicate vocabulary mismatch between customer questions and policy wording.

## 6. Interpretation and limitations

BM25 achieved the highest MRR, although its Hit Rate@3 was equal to the other strategies.

Hybrid retrieval did not outperform BM25 on this particular dataset. Combining retrieval methods does not automatically guarantee better results; ranking quality depends on the vocabulary, document content, and ranking behaviour of the individual methods.

The cross-encoder result is identical to the hybrid result because the cross-encoder model was unavailable. This is a documented fallback, not an independent model comparison.

The retrieval evaluation uses only 16 golden questions and 18 policy documents. Results should therefore be interpreted as a small project evaluation rather than proof of general retrieval performance.

## 7. Conclusion

BM25 was the strongest retrieval strategy according to MRR on this evaluation set. Dense and hybrid retrieval achieved the same Hit Rate@3, but ranked expected documents differently.

The main improvement opportunity is handling semantic and vocabulary differences between customer language and policy wording. These findings will inform the subsequent retrieval-augmented support assistant.