"""Part B Stage 3: neural-network challenger in PyTorch, tasks 17 to 21.

Run from the repository root (after partB_cancel_risk.py):   PYTHONPATH=. python scripts/partB_neural.py
Writes models/cancel_mlp.pt and reports/partB_neural_challenger.md.
"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import INPUT_COLUMNS
from src.reporting import md_table

warnings.filterwarnings("ignore", category=UserWarning)
SEED = 42
COST_FN, COST_FP = 120, 15
BATCH, MAX_EPOCHS, PATIENCE = 256, 60, 8
MODEL_PATH = "models/cancel_mlp.pt"


class CancelMLP(nn.Module):
    """input -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1) (logit)."""

    def __init__(self, n_in):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(n_in, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)  # no batch normalisation and no ReLU after the output layer
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")  # He initialisation
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = torch.relu(self.bn1(self.fc1(x)))   # batch normalisation BEFORE the activation
        x = torch.relu(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)           # raw logits


def cost_per_1000(y, pred):
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000


def best_threshold(y, proba):
    thr = np.round(np.arange(0.05, 0.951, 0.01), 2)
    costs = [cost_per_1000(y, (proba >= t).astype(int)) for t in thr]
    return float(thr[int(np.argmin(costs))])


def evaluate(y, proba, thr):
    pred = (proba >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    return {"PR-AUC": float(average_precision_score(y, proba)), "threshold": thr,
            "recall": tp / int((y == 1).sum()), "precision": tp / max(int(pred.sum()), 1),
            "cost INR per 1,000": cost_per_1000(y, pred)}


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    y_all, y_test = train["cancelled"].to_numpy(), test["cancelled"].to_numpy()

    # same fitted preprocessing as the Stage 2 pipeline (build_features + ColumnTransformer), dense arrays
    stage2 = joblib.load("models/cancel_pipeline.joblib")
    prep = Pipeline(stage2.steps[:2])
    X_all = np.asarray(prep.transform(train[INPUT_COLUMNS]), dtype=np.float32)
    X_test = np.asarray(prep.transform(test[INPUT_COLUMNS]), dtype=np.float32)
    X_tr, X_val, y_tr, y_val = train_test_split(X_all, y_all, test_size=0.2, stratify=y_all, random_state=SEED)
    n_in = X_all.shape[1]

    # ---------------- Task 17: model + parameter count two ways ----------------
    model = CancelMLP(n_in)
    by_formula = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + (2 * 64 + 2 * 32)
    by_torch = sum(p.numel() for p in model.parameters())
    assert by_formula == by_torch, "parameter count mismatch"
    print(f"inputs {n_in} | parameters formula {by_formula} = torch {by_torch}")

    # ---------------- Task 18-20: loss, loop, scheduler, early stopping ----------------
    pos_weight = torch.tensor(float((y_tr == 0).sum() / (y_tr == 1).sum()))
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))),
                        batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    Xv_t = torch.from_numpy(X_val)

    rows, best_auc, best_epoch, wait, best_val_logits = [], -1.0, 0, 0, None
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            optimizer.zero_grad()            # 1. zero the gradients
            logits = model(xb)               # 2. forward pass
            loss = criterion(logits, yb)     # 3. loss
            loss.backward()                  # 4. backward pass
            optimizer.step()                 # 5. optimiser step
            total += loss.item() * len(yb)
            n += len(yb)
        model.eval()
        with torch.no_grad():                # evaluation without gradient tracking
            val_logits = model(Xv_t)
            val_loss = criterion(val_logits, torch.from_numpy(y_val.astype(np.float32))).item()
        val_auc = float(average_precision_score(y_val, torch.sigmoid(val_logits).numpy()))
        lr = optimizer.param_groups[0]["lr"]
        rows.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss, "val_pr_auc": val_auc, "learning_rate": lr})
        scheduler.step(val_auc)
        if val_auc > best_auc:
            best_auc, best_epoch, wait = val_auc, epoch, 0
            best_val_logits = val_logits.clone()
            torch.save(model.state_dict(), MODEL_PATH)
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    stopped = rows[-1]["epoch"]
    print(f"best epoch {best_epoch} val PR-AUC {best_auc:.4f} | stopped after epoch {stopped}")

    # checkpoint reload into a FRESH model
    fresh = CancelMLP(n_in)
    fresh.load_state_dict(torch.load(MODEL_PATH))
    fresh.eval()
    with torch.no_grad():
        reload_logits = fresh(Xv_t)
    max_diff = float((reload_logits - best_val_logits).abs().max())
    assert max_diff < 1e-6, "checkpoint reload mismatch"
    print(f"checkpoint reload max logit difference {max_diff:.2e}")

    # ---------------- Task 21: test comparison ----------------
    mlp_thr = best_threshold(y_val, torch.sigmoid(reload_logits).numpy())  # chosen on validation predictions
    with torch.no_grad():
        p_mlp = torch.sigmoid(fresh(torch.from_numpy(X_test))).numpy()
    stage2_thr = json.load(open("models/cancel_threshold.json"))
    p_s2 = stage2.predict_proba(test[INPUT_COLUMNS])[:, 1]
    comp = pd.DataFrame([
        {"model": f"Stage 2 best: {stage2_thr['model']}", **evaluate(y_test, p_s2, stage2_thr["threshold"])},
        {"model": "Neural network (64-32 MLP)", **evaluate(y_test, p_mlp, mlp_thr)}])
    print(comp.to_string(index=False))
    s2, nn_ = comp.iloc[0], comp.iloc[1]
    nn_wins = nn_["PR-AUC"] > s2["PR-AUC"] and nn_["cost INR per 1,000"] < s2["cost INR per 1,000"]
    if nn_wins:
        rec = (f"Serve the neural network. On the same test orders it has higher precision-recall AUC ({nn_['PR-AUC']:.3f} vs "
               f"{s2['PR-AUC']:.3f}) and lower operating cost (INR {nn_['cost INR per 1,000']:.0f} vs {s2['cost INR per 1,000']:.0f} "
               "per 1,000 orders). The price is interpretability: a 64-32 network cannot be read like logistic coefficients, so "
               "SHAP-style explanations and closer monitoring would be needed before operations staff rely on it.")
    else:
        rec = (f"Serve the Stage 2 model, not the network. The network does not earn its place: its precision-recall AUC is "
               f"{nn_['PR-AUC']:.3f} against {s2['PR-AUC']:.3f}, and at its cost-chosen threshold it costs INR "
               f"{nn_['cost INR per 1,000']:.0f} per 1,000 orders against INR {s2['cost INR per 1,000']:.0f}. "
               "With about 9,600 training rows and a mostly additive signal, the extra flexibility of a neural network brings no "
               "accuracy gain, while the simpler model is easier to explain to operations staff, cheaper to run and simpler "
               "to monitor and retrain.")
    assert len(rec.split()) <= 150

    out = ["# Part B Stage 3 — Neural-network challenger (PyTorch)\n",
           "Every number below is printed or written by `scripts/partB_neural.py` (run: `PYTHONPATH=. python scripts/partB_neural.py`).\n",
           "## 17. Architecture\n",
           f"Inputs: the {n_in} columns produced by the fitted Stage 2 preprocessing (`build_features` + ColumnTransformer from "
           "`models/cancel_pipeline.joblib`), as dense float arrays. Layers: Linear(n, 64) -> BatchNorm -> ReLU -> Linear(64, 32) -> "
           "BatchNorm -> ReLU -> Linear(32, 1); batch normalisation comes before each activation, the output layer has neither; all "
           "linear layers use He (Kaiming) initialisation.\n",
           f"Parameter count by formula: ({n_in} x 64 + 64) + (64 x 32 + 32) + (32 x 1 + 1) + batch-norm scale and shift (2 x 64 + 2 x 32) "
           f"= **{by_formula:,}**; `sum(p.numel() for p in model.parameters())` = **{by_torch:,}** (equal, asserted).\n",
           "## 18-19. Loss, optimiser and training loop\n",
           f"`BCEWithLogitsLoss(pos_weight = negatives/positives = {pos_weight.item():.3f})` on the logits; Adam (lr 0.001). "
           "DataLoader with mini-batches of 256, shuffled each epoch. Each batch follows the five steps: zero the gradients, forward "
           "pass, loss, backward pass, optimiser step. Evaluation runs under `torch.no_grad()`. 20 percent of the training set is "
           "held out as a validation set (stratified, seed 42).\n",
           "## 20. Scheduler, early stopping and checkpoint\n",
           f"ReduceLROnPlateau (factor 0.5, patience 3) on validation precision-recall AUC; early stopping with patience {PATIENCE}, "
           f"cap {MAX_EPOCHS} epochs. Best epoch **{best_epoch}** (validation PR-AUC {best_auc:.4f}); training stopped after epoch "
           f"**{stopped}**{' (early stopping triggered)' if stopped < MAX_EPOCHS else ' (epoch cap reached)'}.\n",
           md_table(pd.DataFrame(rows), "{:.6f}"),
           f"\nBest weights saved with `torch.save(model.state_dict(), \"{MODEL_PATH}\")`, reloaded into a freshly constructed model; "
           f"maximum absolute logit difference on the validation set = {max_diff:.2e} (< 1e-6, asserted).\n",
           "## 21. Test-set comparison\n",
           f"Thresholds were chosen by business cost before touching the test set: the Stage 2 model's from training out-of-fold "
           f"predictions ({stage2_thr['threshold']:.2f}), the network's from its validation predictions ({mlp_thr:.2f}).\n",
           md_table(comp),
           "\n**Recommendation.** " + rec + "\n"]
    with open("reports/partB_neural_challenger.md", "w") as f:
        f.write("\n".join(out) + "\n")
    print("wrote reports/partB_neural_challenger.md")


if __name__ == "__main__":
    main()
