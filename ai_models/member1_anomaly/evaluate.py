"""Evaluate on held-out SYNTHETIC data. Writes results/metrics.json."""
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, average_precision_score
from .anomaly_detector import load_artifact
from .config import *

art = load_artifact()
df = pd.read_csv(EVAL_CSV)
s = -art["model"].score_samples(df[FEATURES]); df["score"] = s
df["pred_if_only"] = (s > art["threshold"]).astype(int)
b = art["extreme_bounds"]
ext = pd.concat([~df[f].between(*b[f]) for f in FEATURES], axis=1).any(axis=1)
df["pred"] = (df.pred_if_only.astype(bool) | ext).astype(int)
y = df.is_anomaly
res = {
    "note": "Synthetic, author-generated anomalies. Sanity check only; NOT real-world accuracy.",
    "n_normal": int((y == 0).sum()), "n_anomaly": int((y == 1).sum()),
    "roc_auc": round(roc_auc_score(y, s), 4), "pr_auc": round(average_precision_score(y, s), 4),
    "precision": round(precision_score(y, df.pred), 4), "recall": round(recall_score(y, df.pred), 4),
    "f1": round(f1_score(y, df.pred), 4),
    "hybrid_false_positive_rate_on_normal": round(float(df.loc[y == 0, "pred"].mean()), 4),
    "isolation_forest_only": {"recall": round(recall_score(y, df.pred_if_only), 4),
        "precision": round(precision_score(y, df.pred_if_only), 4),
        "recall_by_type": {t: round(float(g.pred_if_only.mean()), 3) for t, g in df[y == 1].groupby("anomaly_type")}},
    "hybrid_recall_by_type": {t: round(float(g.pred.mean()), 3) for t, g in df[y == 1].groupby("anomaly_type")},
}
Path("results").mkdir(exist_ok=True)
json.dump(res, open("results/metrics.json", "w"), indent=2)
print(json.dumps(res, indent=2))
