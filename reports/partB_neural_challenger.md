# Part B Stage 3 — Neural-network challenger (PyTorch)

Every number below is printed or written by `scripts/partB_neural.py` (run: `PYTHONPATH=. python scripts/partB_neural.py`).

## 17. Architecture

Inputs: the 28 columns produced by the fitted Stage 2 preprocessing (`build_features` + ColumnTransformer from `models/cancel_pipeline.joblib`), as dense float arrays. Layers: Linear(n, 64) -> BatchNorm -> ReLU -> Linear(64, 32) -> BatchNorm -> ReLU -> Linear(32, 1); batch normalisation comes before each activation, the output layer has neither; all linear layers use He (Kaiming) initialisation.

Parameter count by formula: (28 x 64 + 64) + (64 x 32 + 32) + (32 x 1 + 1) + batch-norm scale and shift (2 x 64 + 2 x 32) = **4,161**; `sum(p.numel() for p in model.parameters())` = **4,161** (equal, asserted).

## 18-19. Loss, optimiser and training loop

`BCEWithLogitsLoss(pos_weight = negatives/positives = 14.277)` on the logits; Adam (lr 0.001). DataLoader with mini-batches of 256, shuffled each epoch. Each batch follows the five steps: zero the gradients, forward pass, loss, backward pass, optimiser step. Evaluation runs under `torch.no_grad()`. 20 percent of the training set is held out as a validation set (stratified, seed 42).

## 20. Scheduler, early stopping and checkpoint

ReduceLROnPlateau (factor 0.5, patience 3) on validation precision-recall AUC; early stopping with patience 8, cap 60 epochs. Best epoch **6** (validation PR-AUC 0.2260); training stopped after epoch **14** (early stopping triggered).

| epoch | train_loss | val_loss | val_pr_auc | learning_rate |
|---|---|---|---|---|
| 1.000000 | 1.328495 | 1.187585 | 0.156470 | 0.001000 |
| 2.000000 | 1.207063 | 1.142022 | 0.193077 | 0.001000 |
| 3.000000 | 1.150000 | 1.133520 | 0.199406 | 0.001000 |
| 4.000000 | 1.112663 | 1.120790 | 0.204842 | 0.001000 |
| 5.000000 | 1.084121 | 1.120296 | 0.215013 | 0.001000 |
| 6.000000 | 1.065746 | 1.112441 | 0.225953 | 0.001000 |
| 7.000000 | 1.044839 | 1.116879 | 0.221803 | 0.001000 |
| 8.000000 | 1.028667 | 1.121983 | 0.217787 | 0.001000 |
| 9.000000 | 1.015943 | 1.122129 | 0.218639 | 0.001000 |
| 10.000000 | 0.999716 | 1.129649 | 0.217230 | 0.001000 |
| 11.000000 | 0.994664 | 1.125121 | 0.219178 | 0.000500 |
| 12.000000 | 0.979063 | 1.137486 | 0.214474 | 0.000500 |
| 13.000000 | 0.973401 | 1.138735 | 0.218133 | 0.000500 |
| 14.000000 | 0.968391 | 1.142124 | 0.216754 | 0.000500 |

Best weights saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")`, reloaded into a freshly constructed model; maximum absolute logit difference on the validation set = 0.00e+00 (< 1e-6, asserted).

## 21. Test-set comparison

Thresholds were chosen by business cost before touching the test set: the Stage 2 model's from training out-of-fold predictions (0.10), the network's from its validation predictions (0.61).

| model | PR-AUC | threshold | recall | precision | cost INR per 1,000 |
|---|---|---|---|---|---|
| Stage 2 best: (a) logistic regression, default | 0.2443 | 0.1000 | 0.5159 | 0.1871 | 6020.0669 |
| Neural network (64-32 MLP) | 0.2107 | 0.6100 | 0.5159 | 0.1828 | 6082.7759 |

**Recommendation.** Serve the Stage 2 model, not the network. The network does not earn its place: its precision-recall AUC is 0.211 against 0.244, and at its cost-chosen threshold it costs INR 6083 per 1,000 orders against INR 6020. With about 9,600 training rows and a mostly additive signal, the extra flexibility of a neural network brings no accuracy gain, while the simpler model is easier to explain to operations staff, cheaper to run and simpler to monitor and retrain.

