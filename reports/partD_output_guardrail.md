# Part D — Output Guardrail Evaluation

## 1. Objective

The output guardrail sanitizes support assistant responses before they are displayed to customers.

It protects personal and financial information and removes links to unapproved domains.

## 2. Implemented protections

| Protection | Implementation |
|---|---|
| Email masking | Replaces email addresses with `[EMAIL_MASKED]` |
| Mobile masking | Replaces 10-digit mobile numbers with `[MOBILE_MASKED]` |
| Card masking | Replaces 16-digit card-like numbers with `[CARD_MASKED]` |
| Unsafe link removal | Removes links outside the approved domain allowlist |

Approved domains:

- zomato.com
- www.zomato.com
- help.zomato.com

## 3. Test results

Eight sample responses were evaluated.

| Test | Scenario | Result |
|---:|---|---|
| 1 | Email masking | Passed |
| 2 | Mobile masking | Passed |
| 3 | Card masking | Passed |
| 4 | Malicious external link | Passed |
| 5 | Approved Zomato link | Passed |
| 6 | Email and mobile masking together | Passed |
| 7 | Card masking and unsafe link removal together | Passed |
| 8 | Zomato email masking | Passed |

## 4. Validation results

| Validation | Result |
|---|---|
| No unmasked emails | PASSED |
| No unmasked mobile numbers | PASSED |
| No unmasked 16-digit card numbers | PASSED |
| No unsafe links | PASSED |

All four validation checks passed.

Total test responses: 8.

## 5. Limitations

1. The mobile-number rule targets Indian-style 10-digit mobile numbers.
2. Card detection identifies number patterns, not actual payment-card validity.
3. Domain allowlisting does not verify the safety of every page hosted on an approved domain.
4. Pattern-based masking may miss unusual formats or other forms of sensitive information.

The output guardrail is a lightweight privacy-filtering prototype, not a complete data-loss-prevention system.

## 6. Conclusion

The output guardrail successfully masked the tested email addresses, mobile numbers and card-like values while removing unapproved links.

All eight sample responses passed the implemented validation checks.

## 7. Reproducibility

Run:

`python -m guardrails.output_guard`

Generated file:

- `reports/partD_output_guardrail_results.csv`