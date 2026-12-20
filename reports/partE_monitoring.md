# Part E — Model Monitoring Report

Monitoring date (UTC): 2026-12-20

## Request summary

- Prediction requests: 200
- Total model predictions: 400
- Endpoints: ETA and cancellation risk
- Privacy-safe sample logs: 40
- Customer IDs and order IDs excluded.

## Latency metrics

| Endpoint | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---:|---:|---:|
| eta | 8.9326 | 10.7193 | 25.6863 |
| cancel-risk | 9.0183 | 10.9426 | 13.7224 |

## Privacy

Logs contain request numbers, timestamps, endpoint names, status codes, latency and model predictions.

Customer IDs and order IDs are excluded.

## Limitations

This experiment measures local model prediction latency. It does not measure full production API or network latency.

The 200 requests reuse held-out test rows when necessary. They are not 200 independent real customer requests.

The monitoring data uses the imputed held-out test dataset.