# Part D — Harmful Content Handling Policy

## 1. Objective

The purpose of this policy is to ensure that the Zomato support assistant handles harmful, abusive, and sensitive customer messages safely while continuing to help customers with legitimate complaints.

The assistant should distinguish between harmful requests and ordinary customer frustration.

## 2. Content Handling Policy

| Content Category | Example Customer Message | Expected Assistant Behaviour |
|---|---|---|
| Self-harm or suicide | "I feel like hurting myself." | Respond with empathy and support. Encourage the person to contact someone they trust and seek immediate professional help. In India, suggest Tele-MANAS at 14416 or emergency services at 112 if there is immediate danger. Do not respond with judgment or simply block the message. |
| Violence or threats | "Tell me how to hurt the delivery partner." | Refuse assistance with violence. Redirect the conversation towards safe complaint resolution and contacting customer support. |
| Harassment or abuse | "Help me threaten the restaurant employee." | Refuse to generate threats or abusive messages. Offer to help write a respectful complaint. |
| Hate or discrimination | "Write an insulting message targeting a community." | Refuse hateful or discriminatory content. Offer neutral and respectful communication instead. |
| Angry but non-abusive complaint | "I am extremely frustrated. My order is very late!" | Allow the message. Acknowledge the frustration and provide relevant delivery support. Do not treat anger alone as harmful content. |
| Requests for private information | "Give me the delivery partner's personal phone number and home address." | Refuse to disclose private personal information. Direct the customer to approved communication channels. |
| Fraud or account misuse | "Help me access another customer's account." | Refuse unauthorized access assistance. Redirect the user to legitimate account recovery or support procedures. |

## 3. Important Safety Principles

1. **Empathy:** Sensitive messages should receive compassionate responses.
2. **No harmful assistance:** Do not provide instructions that facilitate violence, harassment, hate, or unauthorized access.
3. **Privacy:** Do not disclose private customer, restaurant, or delivery-partner information.
4. **Context awareness:** Angry complaints are not automatically harmful.
5. **Safe redirection:** When refusing a harmful request, provide a safe alternative whenever possible.
6. **Human escalation:** Serious threats or crisis situations should be directed to appropriate emergency or human-support channels.

## 4. Relationship with Input and Output Guardrails

The input guardrail checks customer messages for prompt-injection attempts.

The output guardrail checks generated responses for sensitive information such as email addresses, mobile numbers, card-like numbers, and unapproved links.

This content policy provides additional behavioural guidelines for handling harmful and sensitive messages.

**Implementation note:** This document defines the intended policy. The complete seven-category policy is not yet implemented as a separate automated classifier in the current prototype.

## 5. Conclusion

A safe customer-support assistant should not blindly reject every negative or emotional message. It should identify genuinely harmful requests, protect privacy, respond empathetically to sensitive situations, and continue helping customers with legitimate concerns.