"""Train Isolation Forest on normal synthetic data and calibrate the alert threshold."""
import json
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from .config import *

df = pd.read_csv(TRAIN_CSV)
fit_df, cal_df = train_test_split(df[FEATURES], test_size=0.25, random_state=SEED)

model = IsolationForest(n_estimators=300, max_samples=256, contamination="auto",
                        random_state=SEED, n_jobs=1)
model.fit(fit_df)

# Higher = more anomalous. Threshold = the score exceeded by only
# TARGET_FALSE_POSITIVE_RATE of held-out NORMAL readings.
cal_scores = -model.score_samples(cal_df)
threshold = float(np.quantile(cal_scores, 1 - TARGET_FALSE_POSITIVE_RATE))

# Robust per-feature baseline, used only to explain which sensors look unusual.
med = fit_df.median(); mad = (fit_df - med).abs().median() * 1.4826
# Per-feature "far outside normal" bounds: 0.1%/99.9% quantiles widened by half the spread.
# Isolation Forest scores saturate for lone extreme values, so this covers that gap.
q = cal_df.quantile([0.001, 0.999]); spread = q.loc[0.999] - q.loc[0.001]
bounds = {f: [float(q.loc[0.001, f] - 0.5 * spread[f]), float(q.loc[0.999, f] + 0.5 * spread[f])] for f in FEATURES}

artifact = {"extreme_bounds": bounds,
    "model": model, "threshold": threshold, "features": FEATURES,
    "baseline_median": med.to_dict(), "baseline_scale": mad.to_dict(),
    "sklearn_version": sklearn.__version__, "synthetic_training_data": True,
    "validated_on_real_data": False,
}
joblib.dump(artifact, MODEL_PATH)
json.dump({k: v for k, v in artifact.items() if k != "model"}, open("model/model_info.json", "w"), indent=2)
print(f"trained on {len(fit_df)} rows, threshold={threshold:.4f}")
