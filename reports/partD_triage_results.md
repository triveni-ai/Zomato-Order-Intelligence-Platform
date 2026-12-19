# Part D — Ticket Triage Evaluation

## 1. Objective

The objective of ticket triage is to automatically classify customer-support tickets into predefined categories so that customer issues can be identified and routed efficiently.

The project evaluates zero-shot and few-shot prompt approaches using a sample of 100 tickets.

## 2. Dataset Preparation

| Description | Count |
|---|---:|
| Original tickets | 600 |
| Eligible tickets | 503 |
| Excluded account tickets | 97 |
| Evaluation sample | 100 |

Account tickets were excluded because the source dataset's account category was not included in the selected ground-truth mapping for this experiment.

### Category Mapping

| Original Category | Triage Category |
|---|---|
| wrong_item | food_quality |
| payment_failure | payment |
| refund | refund |
| delivery_delay | delivery_issue |
| food_quality | food_quality |
| account | Excluded |

The six allowed output labels were:

- order_status
- cancellation
- refund
- payment
- delivery_issue
- food_quality

## 3. Prompt Design

Two prompts were created:

1. `prompts/triage_zero_shot.txt`
2. `prompts/triage_few_shot.txt`

The zero-shot prompt provides the classification role, task, allowed categories, and JSON output requirements.

The few-shot prompt additionally includes six worked examples, one for each allowed category.

A text-overlap check was performed to ensure that the few-shot examples did not overlap with the evaluation ticket texts.

**Result: PASSED.**

## 4. Evaluation Results

| Metric | Zero-shot | Few-shot |
|---|---:|---:|
| Evaluation tickets | 100 | 100 |
| Valid predictions | 100 | 100 |
| Invalid predictions | 0 | 0 |
| Accuracy | 1.0000 | 1.0000 |
| Invalid output rate | 0.0000 | 0.0000 |

Both approaches achieved 100% accuracy on the selected evaluation sample.

## 5. Per-Class Results

Both approaches produced the same per-class results.

| Category | Precision | Recall |
|---|---:|---:|
| order_status | 0.0000 | 0.0000 |
| cancellation | 0.0000 | 0.0000 |
| refund | 1.0000 | 1.0000 |
| payment | 1.0000 | 1.0000 |
| delivery_issue | 1.0000 | 1.0000 |
| food_quality | 1.0000 | 1.0000 |

The `order_status` and `cancellation` categories had no ground-truth examples in the selected evaluation sample. Therefore, their zero precision and recall reflect the absence of evaluation support, not demonstrated classification failures.

## 6. Confusion Matrix

A six-category confusion matrix was generated for both approaches and saved in the evaluation results.

The matrix showed correct classification for all 100 evaluated tickets. No invalid predictions were produced.

## 7. Comparison and Interpretation

Both zero-shot and few-shot approaches achieved identical results:

- Accuracy: 100%
- Invalid output rate: 0%
- Valid predictions: 100 out of 100

There was no measurable improvement from adding few-shot examples.

However, these results must be interpreted carefully. The available hardware had limited free memory, so a deterministic keyword-based fallback classifier was used instead of an actual local language model.

Both prompt files were evaluated through the same deterministic classification logic. Therefore, the results do not demonstrate that few-shot prompting improves the performance of an LLM.

## 8. Limitations

- The deterministic fallback classifier is not an actual LLM.
- Keyword-based rules may