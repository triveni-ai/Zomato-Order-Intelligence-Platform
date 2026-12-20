
# Part E — Model Cards and Human Oversight

## 1. ETA Prediction Model Card

### Model purpose
Predict the estimated food delivery time in minutes using order, restaurant, distance, weather, and operational information.

### Model details
- Model: Linear Regression
- Task: Regression
- Training rows: 9,568
- Input processing: Saved preprocessing and feature-engineering pipeline
- Saved model: `models/eta_pipeline.joblib`

### Test performance
| Metric | Result |
|---|---:|
| MAE | 3.45 minutes |
| RMSE | 4.69 minutes |
| R² | 0.8949 |

### Intended use
- Provide an estimated delivery time.
- Support operational planning.
- Help customers understand expected delivery duration.

### Limitations and risks
- Predictions depend on the quality and representativeness of historical data.
- Unexpected traffic, restaurant delays, weather changes, and rider availability may affect actual delivery time.
- The model estimates delivery time; it does not guarantee an exact arrival time.

### Human oversight
- Operations staff should review unusual or implausible predictions.
- Customers should be shown estimates as approximate values.
- The model should be monitored for performance degradation.

---

## 2. Cancellation Risk Model Card

### Model purpose
Estimate the probability that an order will be cancelled so that appropriate operational attention can be given to potentially risky orders.

### Model details
- Model: Logistic Regression
- Task: Binary classification
- Training rows: 9,568
- Saved model: `models/cancel_pipeline.joblib`
- Decision threshold: 0.10
- Threshold selected using out-of-fold predictions and business cost assumptions.

### Business cost assumptions
- False negative cost: ₹120
- False positive cost: ₹15

These are project assumptions used for threshold selection, not verified company costs.

### Test performance
| Metric | Result |
|---|---:|
| PR AUC | 0.2109 |
| Precision | 0.1825 |
| Recall | 0.4904 |
| F1-score | 0.2660 |
| Test cost | ₹14,775 |
| Cost per 1,000 test orders | ₹6,176.84 |

### Intended use
- Identify orders that may require additional attention.
- Support operational monitoring and prioritisation.
- Assist human teams in investigating cancellation patterns.

### Limitations and risks
- Cancellation is an imbalanced classification problem.
- A low threshold creates more false positives.
- A risk prediction does not mean that an order will definitely be cancelled.
- Performance can differ across cities.
- The fairness audit found lower recall in Pune (37.50%) than in the other four audited cities.

### Human oversight
- Do not automatically cancel or penalise an order based only on this prediction.
- Human staff should review high-risk cases before taking action.
- Monitor precision, recall, false-positive rate, and false-negative rate across cities.
- Reassess the threshold when business costs or data distributions change.

---

## 3. Support Assistant Model Card

### Model purpose
Retrieve relevant help-centre policy information and provide grounded answers to common customer-support questions.

### Model details
- Retrieval store: ChromaDB
- Retrieval methods evaluated: TF-IDF dense retrieval, BM25, hybrid retrieval
- Selected RAG threshold: 0.25
- Embedding fallback: TF-IDF with cosine similarity
- Answer generation: Deterministic policy-text response stub
- Cross-encoder: Unavailable; hybrid retrieval used as fallback.

### Retrieval evaluation
| Method | Hit Rate@3 | MRR |
|---|---:|---:|
| Dense | 0.75 | 0.5495 |
| BM25 | 0.75 | 0.6224 |
| Hybrid | 0.75 | 0.5599 |
| Cross-encoder fallback | 0.75 | 0.5599 |

### Intended use
- Retrieve relevant help-centre policies.
- Answer supported questions using available policy text.
- Refuse questions when relevant policy information is unavailable.

### Limitations and risks
- The current implementation is a deterministic fallback, not a production LLM.
- Retrieval may return an irrelevant policy or miss a relevant one.
- The evaluation dataset is limited.
- Some near-domain unsupported questions may receive an answer from an incorrectly retrieved policy.

### Human oversight
- Refund disputes and sensitive account issues should be escalated to human support.
- Policy changes must be reflected in the knowledge base.
- Review incorrect answers and false refusals.
- Never treat a retrieved answer as proof that a refund or compensation has been approved.

---

## 4. Human Oversight Framework

| Situation | Required action |
|---|---|
| Unusually high ETA | Operations review |
| High cancellation risk | Human review before intervention |
| Customer refund dispute | Escalate to support staff |
| Low retrieval confidence | Refuse or escalate |
| Suspected prompt injection | Block unsafe request |
| Significant data drift | Investigate before relying on predictions |
| City-level performance gap | Investigate model behaviour and data quality |

## 5. Monitoring and Review Plan

1. Monitor prediction latency and API errors.
2. Recalculate model performance when new labelled data becomes available.
3. Review drift indicators regularly.
4. Compare cancellation performance across cities.
5. Review support-assistant failures and customer complaints.
6. Retrain or recalibrate models only after evaluation and approval.
7. Maintain versioned model files and documented decisions.

## 6. Responsible Use Statement

This project is an educational capstone MVP, not a production-ready Zomato system.

Predictions are decision-support signals, not final decisions. Human review is required for consequential customer or operational actions.

The models and fallback components should be independently validated before any real-world deployment.
