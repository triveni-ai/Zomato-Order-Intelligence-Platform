# Part D — RAG Support Assistant Evaluation

## 1. Objective

The objective was to build a retrieval-augmented support assistant that answers customer questions using the Zomato help-center knowledge base and refuses questions that cannot be answered from the available policies.

The knowledge base contained 18 policy documents.

The evaluation used:
- 16 answerable golden questions.
- 8 out-of-scope questions.
- 4 near-domain out-of-scope questions.
- 4 far-domain out-of-scope questions.

## 2. Implementation

The assistant uses:

- TF-IDF with unigram and bigram features for dense cosine similarity.
- BM25 for policy retrieval.
- Manually designed query expansion to handle differences between customer vocabulary and policy wording.
- A configurable similarity threshold.
- A deterministic answer stub that returns retrieved policy text verbatim.
- A fixed refusal response when a question is considered unsupported.

The refusal response is:

"I don't have information about that. Please contact support."

A local generative language model was not used because of the available machine memory constraints. The deterministic implementation is a documented fallback.

## 3. Query expansion

Customer questions often use different words from the official policies.

Query expansion adds related policy terms before retrieval.

Examples:

| Customer wording | Expanded policy vocabulary |
|---|---|
| Never received | Missing item, wrong item, refund |
| Compensated | Refund, compensation |
| Money comes back | Refund, original payment method |
| Not picking up calls | Rider cannot be reached |
| Personal data erased | Account deletion |
| Spoiled food | Food quality complaint |
| UPI debited | Money debited, order not placed |
| Payouts | Paid out, Tuesday |

This improved retrieval for several customer questions that previously failed because of vocabulary mismatch.

## 4. Similarity threshold evaluation

The following thresholds were evaluated:

0.25, 0.30, 0.35, 0.40, 0.45 and 0.50.

| Threshold | Golden answered | Golden answer share | OOS refused | OOS refusal share | Combined correct behaviour |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 14 | 0.8750 | 7 | 0.8750 | 0.8750 |
| 0.30 | 13 | 0.8125 | 7 | 0.8750 | 0.8333 |
| 0.35 | 11 | 0.6875 | 8 | 1.0000 | 0.7917 |
| 0.40 | 10 | 0.6250 | 8 | 1.0000 | 0.7500 |
| 0.45 | 9 | 0.5625 | 8 | 1.0000 | 0.7083 |
| 0.50 | 5 | 0.3125 | 8 | 1.0000 | 0.5417 |

The combined correct-behaviour rate is calculated as:

(Golden questions answered + OOS questions refused) / 24

The highest value was 0.8750 at threshold 0.25.

Therefore, 0.25 was selected using the specified threshold-selection rule, with the lower threshold preferred in case of a tie.

## 5. Selected threshold results

At threshold 0.25:

- Golden questions answered: 14/16.
- Golden correct-document share: 14/16 = 87.50%.
- Out-of-scope questions refused: 7/8 = 87.50%.
- Combined correct behaviour: 21/24 = 87.50%.

The two golden questions that were refused were:

1. Missing paneer roll compensation.
2. The question asking what policy ZPOL-GC-04 contains.

The gift-card failure occurred because the final lexical-overlap safeguard compared question terms with policy text without including the document ID.

## 6. Out-of-scope failure analysis

One near-domain out-of-scope question was incorrectly answered:

Question: "Can I get a refund if I cancelled after the restaurant accepted my order but before cooking started?"

Retrieved policy: ZPOL-RF-03.

The retrieved policy concerns cancellation after preparation has started. It does not establish the policy for cancellation before preparation begins.

This is a false acceptance and demonstrates that lexical similarity alone cannot guarantee that a retrieved policy answers the customer's actual question.

The other seven out-of-scope questions were refused.

## 7. Limitations

1. Query expansion uses a manually maintained dictionary rather than a learned semantic model.
2. TF-IDF does not fully understand sentence meaning or intent.
3. Similarity thresholds can reject valid questions or accept unrelated questions.
4. The deterministic answer stub returns policy text instead of generating natural-language answers.
5. The evaluation uses a small dataset of 24 questions.
6. The final lexical-overlap safeguard has limitations, particularly for exact document-ID questions.

## 8. Conclusion

The selected threshold of 0.25 achieved an 87.50% combined correct-behaviour rate.

Query expansion improved retrieval of customer questions containing vocabulary different from the official policy wording.

However, the remaining false refusal and false acceptance cases demonstrate the importance of testing both retrieval relevance and answer grounding.

The system is a deterministic RAG prototype rather than a production-ready generative support assistant.

## 9. Reproducibility

Run:

`python -m scripts.partD_rag_assistant`

Generated evaluation files:

- `reports/partD_rag_threshold_results.csv`
- `reports/partD_rag_answers.json`