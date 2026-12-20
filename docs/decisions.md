# Decision records and risk register

## DR-1 — Exclude `prep_time_min` and `rider_load` from both models
- **Context.** The ETA is shown, and the cancellation risk is needed, when the customer places the order. The actual kitchen preparation time is only known after the food is ready, and the rider load depends on which rider is assigned, which happens after the order is placed.
- **Decision.** Both columns are excluded from every model (leakage register in `reports/partB_eta_model.md` and `reports/partB_cancel_risk.md`); the restaurant's historical `avg_prep_min` is used instead. The API therefore does not ask for them. They are still monitored for drift as data inputs.
- **Consequence.** The models only use information that really exists at prediction time. The cost is accuracy: the cancellation model's cross-validated PR-AUC is about 0.20 instead of about 0.26 with `rider_load` (sensitivity check in the Stage 2 report).

## DR-2 — Choose the cancellation threshold by business cost, not at 0.5
- **Context.** Only about 6.5 percent of orders are cancelled. A missed cancellation costs INR 120 (wasted rider dispatch); a needless confirmation call costs INR 15.
- **Decision.** The threshold that minimises (120 x missed + 15 x needless flags) on training out-of-fold predictions is used (`models/cancel_threshold.json`). For the oversight bands, an automated confirmation message is assumed to cost INR 2 (push notification or SMS plus handling); this assumption should be replaced by the real figure from finance.
- **Consequence.** The service flags far more orders than a 0.5 threshold would; precision is low by design, so every action on a flag must be cheap and reversible (message or call, never refusal of service).

## DR-3 — Serve the simple models, not the most complex ones
- **Context.** For the ETA, Lasso had the lowest cross-validated RMSE of 41 runs, beating random forest and XGBoost. For cancellation, plain logistic regression won the five-approach comparison and the PyTorch network did not beat it on the test set.
- **Decision.** Serve Lasso (ETA) and logistic regression (cancellation risk).
- **Consequence.** Smaller artefacts (a few kilobytes), faster responses, coefficients that can be explained to operations staff, simpler retraining. The neural network is kept in the repository only as a documented challenger.

## DR-4 — Support assistant runs on a free local model with retrieval and guardrails
- **Context.** The brief requires no paid or account-gated API. A small local model (Qwen2.5-0.5B-Instruct) can be wrong on its own.
- **Decision.** Answers are generated only from retrieved policy text; questions whose best retrieval similarity is below the threshold are refused without generating; inputs pass an injection check and a harm policy; outputs are masked for personal data and non-allow-listed links.
- **Consequence.** The assistant refuses more than a larger model would and can still misread a policy (see the judge and component-wise failure tables in the Part D report); a human support route stays available.

## Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Data drift (new cities, seasons, festivals) degrades both models | medium | high | weekly PSI/KS checks (`mlops/drift.py`), retraining rule, release gates |
| Cancellation flags treated as a judgement about the customer | medium | high | flags only trigger reversible confirmations; model card states the limits |
| City-level differences in flag rates (selection ratio below 0.80) | medium | medium | monthly fairness report; per-city thresholds if the gap persists |
| Small language model gives a wrong policy answer | high | medium | retrieval grounding, threshold refusal, judge evaluation, human support route |
| Prompt injection or abusive input | medium | medium | two-level input guard and harm policy; output guard |
| Personal data leaking into logs | low | high | logs store no request bodies or identifiers; output guard masks e-mails, phones, cards |
| Loading a tampered model file (pickle can run code) | low | high | load models only from this repository and check the SHA-256 recorded in the reports |
