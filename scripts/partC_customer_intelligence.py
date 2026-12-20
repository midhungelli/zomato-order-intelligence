"""Part C: customer segmentation, anomaly detection and item-based restaurant recommendation.

Run from the repository root:   PYTHONPATH=. python scripts/partC_customer_intelligence.py
Writes reports/partC_customer_intelligence.md. Seed 42 everywhere.
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.reporting import md_table

SEED = 42
SEG_COLS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
ANOM_COLS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]

# segment naming: the feature on which a segment stands out most (largest positive z of its centroid)
SEGMENT_NAMES = {
    "monthly_orders": ("Frequent regulars", "Loyalty tier: free delivery after the 8th order each month to protect frequency."),
    "avg_order_value_inr": ("Big-basket spenders", "Premium restaurant placements and priority delivery; no discounts needed."),
    "promo_share": ("Deal-seekers", "Targeted, capped coupons at off-peak hours so promotions fill idle capacity instead of eroding margin."),
    "late_night_share": ("Late-night orderers", "Keep more riders on shift after 11 pm in their cities and push late-night menus."),
    None: ("Occasional light users", "Win-back push notification with a one-time first-order-of-the-month offer."),
}


def dunn_index(X, labels):
    """Minimum distance between points of different clusters / maximum distance between two points of the same cluster."""
    D = cdist(X, X)
    same = labels[:, None] == labels[None, :]
    min_between = D[~same].min()
    max_within = D[same].max()
    return float(min_between / max_within)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


class ItemCF:
    """Item-based collaborative filtering on mean-centred ratings (unrated = 0), cosine similarity."""

    def __init__(self, ratings, n_users, n_items, k=10):
        self.k = k
        self.global_mean = float(ratings["rating"].mean())
        R = np.full((n_users + 1, n_items + 1), np.nan)            # index = id (row/col 0 unused)
        R[ratings["user_id"].to_numpy(), ratings["restaurant_id"].to_numpy()] = ratings["rating"].to_numpy()
        self.rated = ~np.isnan(R)
        counts = self.rated.sum(axis=1)
        sums = np.nansum(R, axis=1)
        self.user_mean = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
        C = np.where(self.rated, R - self.user_mean[:, None], 0.0)  # mean-centred, unrated counts as 0
        norms = np.linalg.norm(C, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.S = (C.T @ C) / np.outer(norms, norms)
        self.S = np.nan_to_num(self.S)
        self.C = C

    def predict(self, u, i):
        if np.isnan(self.user_mean[u]):
            return self.global_mean                                 # no training rating at all
        items = np.flatnonzero(self.rated[u])
        sims = self.S[i, items]
        keep = sims > 0
        items, sims = items[keep], sims[keep]
        if len(items) == 0:
            return float(self.user_mean[u])                         # no neighbour with positive similarity
        order = np.lexsort((items, -sims))[: self.k]                 # highest similarity, ties -> smaller restaurant_id
        items, sims = items[order], sims[order]
        return float(self.user_mean[u] + np.sum(sims * self.C[u, items]) / np.sum(np.abs(sims)))


def main():
    out = ["# Part C — Customer segmentation, anomaly detection and restaurant recommendation\n",
           "Every number below is printed or written by `scripts/partC_customer_intelligence.py` "
           "(run: `PYTHONPATH=. python scripts/partC_customer_intelligence.py`).\n"]

    # ---------------- Task 1: segmentation ----------------
    cust = pd.read_csv("data/customers.csv")
    Z = StandardScaler().fit_transform(cust[SEG_COLS])
    k_rows, fits = [], {}
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
        fits[k] = km
        k_rows.append({"K": k, "within-cluster SS": float(km.inertia_), "Dunn index": dunn_index(Z, km.labels_)})
    k_tbl = pd.DataFrame(k_rows)
    k_tbl["SS drop vs K-1 (%)"] = (-k_tbl["within-cluster SS"].pct_change() * 100)
    best_dunn_k = int(k_tbl.loc[k_tbl["Dunn index"].idxmax(), "K"])
    # elbow: last K whose step still removes at least 15 percent of the remaining within-cluster SS
    drops = k_tbl.set_index("K")["SS drop vs K-1 (%)"]
    elbow_k = int(max([k for k in drops.index[1:] if drops[k] >= 15] or [2]))
    chosen_k = elbow_k
    print(k_tbl.round(4).to_string(index=False))
    print(f"elbow K {elbow_k} | best Dunn K {best_dunn_k} | chosen K {chosen_k}")

    out.append("## 1. Segmentation (K-Means on the four standardised behavioural columns, n_init=10, seed 42)\n")
    out.append("Dunn index = minimum distance between points of different clusters / maximum distance between two points of the "
               "same cluster, computed from that definition on the full pairwise distance matrix (higher = better separated).\n")
    out.append(md_table(k_tbl))
    out.append(f"\nElbow: the within-cluster sum of squares falls steeply up to K = {elbow_k} (each step removes at least 15 percent), "
               f"then the drops flatten. The Dunn index is highest at K = {best_dunn_k}. "
               + (f"Both metrics agree, so **K = {chosen_k}** is chosen." if best_dunn_k == chosen_k else
                  f"The two metrics disagree; **K = {chosen_k}** is chosen from the elbow because the Dunn index uses only the single "
                  "closest pair and the single widest cluster, so one borderline customer can move it, while the elbow uses every point.")
               + "\n")

    # ---------------- Task 2: profiles + PCA ----------------
    km = fits[chosen_k]
    cust["segment"] = km.labels_
    centre_z = pd.DataFrame(km.cluster_centers_, columns=SEG_COLS)
    prof = cust.groupby("segment")[SEG_COLS].mean()
    prof.insert(0, "size", cust["segment"].value_counts().sort_index())
    names, actions, used = [], [], set()
    for s in prof.index:
        top = centre_z.loc[s].idxmax()
        key = top if centre_z.loc[s, top] > 0.3 else None
        name, action = SEGMENT_NAMES[key]
        if name in used:
            name = f"{name} ({s})"
        used.add(name)
        names.append(name)
        actions.append(action)
    prof.insert(0, "segment name", names)
    prof["recommended action"] = actions
    pca = PCA(random_state=SEED).fit(Z)
    evr = pca.explained_variance_ratio_
    assert abs(evr.sum() - 1) < 1e-6
    n95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
    cent2d = PCA(n_components=2, random_state=SEED).fit(Z).transform(km.cluster_centers_)
    out.append("## 2. Segment profiles and dimensionality reduction\n")
    out.append("Size and mean of every original (unscaled) feature per segment; the name comes from the feature on which the segment's "
               "standardised centroid is highest:\n")
    out.append(md_table(prof.reset_index(), "{:.3f}"))
    out.append("\nPCA on the four standardised features — explained-variance ratio per component:\n")
    out.append(md_table(pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(evr))], "explained variance ratio": evr,
                                      "cumulative": np.cumsum(evr)}), "{:.6f}"))
    out.append(f"\nThe ratios sum to {evr.sum():.6f}. **{n95}** components are needed to keep 95 percent of the variance.\n")
    out.append("Two-dimensional PCA coordinates of each cluster centroid:\n")
    out.append(md_table(pd.DataFrame({"segment": prof.index, "segment name": names, "PC1": cent2d[:, 0], "PC2": cent2d[:, 1]})))
    out.append(f"\nLimitation: with only four features that are not strongly correlated, PCA cannot compress much — {n95} of 4 components "
               "are still needed for 95 percent of the variance, so a 2-D picture hides real differences between segments. Its "
               "components are also mixtures of all four behaviours, so they are harder to explain to a marketing team than the "
               "original columns.\n")
    print("segments:", dict(zip(names, prof["size"].tolist())), "| PCA components for 95%:", n95)

    # ---------------- Task 3: anomaly detection ----------------
    orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
    for c in ANOM_COLS:
        orders[c] = orders[c].fillna(orders[c].median())
    truth = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
    in_data = orders["order_id"].isin(truth)
    n_truth = int(in_data.sum())
    v = orders["order_value_inr"]

    def score(flags, name):
        flags = np.asarray(flags, dtype=bool)
        tp = int((flags & in_data).sum())
        prec = tp / flags.sum() if flags.sum() else 0.0
        rec = tp / n_truth
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        return {"method": name, "flagged": int(flags.sum()), "true positives": tp, "precision": prec, "recall": rec, "F1": f1}

    z = (v - v.mean()) / v.std()
    q1, q3 = v.quantile([0.25, 0.75])
    iqr = q3 - q1
    iso = IsolationForest(contamination=0.01, random_state=SEED).fit(orders[ANOM_COLS])
    anom_tbl = pd.DataFrame([
        score(z.abs() > 3, "(a) z-score on order_value_inr, |z| > 3"),
        score(~v.between(q1 - 1.5 * iqr, q3 + 1.5 * iqr), "(b) IQR rule on order_value_inr"),
        score(iso.predict(orders[ANOM_COLS]) == -1, "(c) Isolation Forest, 5 features, contamination 0.01"),
    ])
    out.append("## 3. Anomaly detection (cleaned orders, training and test together)\n")
    out.append(f"{len(orders):,} cleaned orders; missing numeric values filled with the median. `anomaly_truth.csv` lists 120 "
               f"injected orders, of which **{n_truth}** survived Part A cleaning (recall is measured against these).\n")
    out.append(md_table(anom_tbl))
    print(anom_tbl.round(4).to_string(index=False))

    # ---------------- Task 4: sensitivity ----------------
    sens = pd.DataFrame([score(IsolationForest(contamination=c, random_state=SEED).fit(orders[ANOM_COLS]).predict(orders[ANOM_COLS]) == -1,
                               f"Isolation Forest, contamination {c}") for c in [0.005, 0.01, 0.02]])
    train_imp = pd.read_csv("data/train_imputed.csv")
    skew = float(train_imp["order_value_inr"].skew())
    normal = v[~in_data]
    best = pd.concat([anom_tbl, sens]).sort_values("F1", ascending=False).iloc[0]
    out.append("\n## 4. Sensitivity and limits\n")
    out.append(md_table(sens))
    iso_row = anom_tbl.iloc[2]
    deploy = (f"A z-score rule fails when the column is strongly skewed or when many extreme values inflate the mean and standard "
              f"deviation and hide one another (masking). Both are present: `order_value_inr` has skewness {skew:.2f} in the Part A "
              f"training set, and the injected baskets lift the mean from {normal.mean():.0f} to {v.mean():.0f} INR and the standard "
              f"deviation from {normal.std():.0f} to {v.std():.0f} INR, raising the cut-off to {v.mean() + 3 * v.std():.0f} INR. "
              f"The z-score still scores F1 {anom_tbl.iloc[0]['F1']:.3f} here only because every injected basket is far beyond that "
              f"cut-off; smaller frauds would be missed. I would deploy the Isolation Forest (F1 {iso_row['F1']:.3f} at contamination "
              "0.01): it uses five features and no mean or standard deviation.")
    assert len(deploy.split()) <= 120
    out.append("\n" + deploy + "\n")

    # ---------------- Task 5: item-based collaborative filtering ----------------
    inter = pd.read_csv("data/interactions.csv")
    n_users, n_items = int(inter["user_id"].max()), int(inter["restaurant_id"].max())
    sparsity = 1 - len(inter) / (n_users * n_items)
    tr, te = train_test_split(inter, test_size=0.2, random_state=SEED)
    cf = ItemCF(tr, n_users, n_items)
    preds = np.array([cf.predict(u, i) for u, i in zip(te["user_id"], te["restaurant_id"])])
    rmse_global = rmse(te["rating"], np.full(len(te), cf.global_mean))
    rmse_item = rmse(te["rating"], preds)
    print(f"sparsity {sparsity:.4f} | RMSE global-mean {rmse_global:.4f} | item-based {rmse_item:.4f}")

    full = ItemCF(inter, n_users, n_items)
    rec_rows = []
    for u in [1, 2, 3]:
        cand = [i for i in range(1, n_items + 1) if not full.rated[u, i]]
        scored = sorted(((round(full.predict(u, i), 6), i) for i in cand), key=lambda t: (-t[0], t[1]))[:5]
        rec_rows.append({"user_id": u, "ratings in interactions.csv": int(full.rated[u].sum()),
                         "top 5 restaurant_id": ", ".join(str(i) for _, i in scored),
                         "predicted ratings": ", ".join(f"{p:.3f}" for p, _ in scored)})
        print(f"user {u}: {[i for _, i in scored]}")
    out.append("## 5. Item-based collaborative filtering\n")
    out.append(f"`interactions.csv`: {len(inter):,} ratings from {n_users:,} users on {n_items} restaurants; sparsity = 1 - "
               f"ratings / (users x restaurants) = **{sparsity:.4f}**. 20 percent of ratings held out at random (seed 42).\n")
    out.append("Method: build the user-restaurant matrix from the training ratings, subtract each user's own mean (unrated cells = 0), "
               "and compute cosine similarity between restaurant columns. To predict user u on restaurant i, take the restaurants u "
               "rated that have **positive** similarity to i, keep at most **10** with the highest similarity (ties -> smaller "
               "restaurant_id), and predict u's mean + sum(similarity x u's centred rating) / sum(|similarity|). No positive "
               "neighbour -> u's mean; no training rating at all -> the global training mean.\n")
    out.append(md_table(pd.DataFrame([{"predictor": "(i) global training mean", "test RMSE": rmse_global},
                                      {"predictor": "(ii) item-based CF", "test RMSE": rmse_item}])))
    out.append(f"\nThe item-based predictor is **{'lower' if rmse_item < rmse_global else 'higher'}** by {abs(rmse_global - rmse_item):.4f}. "
               f"Even at {sparsity:.1%} sparsity each user has rated about {len(tr) / n_users:.1f} restaurants, and restaurants of the same "
               "cuisine group are rated alike, so mean-centred similarities between restaurants carry real taste information that a "
               "single global average ignores.\n")
    out.append("Top-5 recommendations after refitting on all ratings (restaurants the user already rated anywhere in "
               "`interactions.csv` are excluded; predictions compared after rounding to 6 decimals, ties -> smaller restaurant_id):\n")
    out.append(md_table(pd.DataFrame(rec_rows)))
    out.append("\nA user with very few ratings gets many predictions equal to their own mean, so the tie-break rule decides the list.\n")

    with open("reports/partC_customer_intelligence.md", "w") as f:
        f.write("\n".join(out) + "\n")
    print("wrote reports/partC_customer_intelligence.md")


if __name__ == "__main__":
    main()
