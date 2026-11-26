from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path.home() / "ml-nids"
MODEL_FILE = ROOT / "models/nids_python_candidate.joblib"
LIVE_FILE = ROOT / "results/live/live_flows.csv"
AUDIT_FILE = ROOT / "results/live/feature_mapping_audit.csv"
OUTPUT_FILE = ROOT / "results/live/live_candidate_predictions.csv"

for path in [MODEL_FILE, LIVE_FILE, AUDIT_FILE]:
    if not path.exists():
        sys.exit(f"Required file not found: {path}")

saved = joblib.load(MODEL_FILE)
model = saved["model"]
features = saved["feature_columns"]

if saved.get("time_units") != "seconds":
    sys.exit("Unexpected candidate-model time units.")

audit = pd.read_csv(AUDIT_FILE).set_index("Model feature")

valid_methods = {
    "exact", "normalised name", "known alias", "verified duplicate"
}

missing_features = [f for f in features if f not in audit.index]
if missing_features:
    sys.exit(f"Mapping audit missing features: {missing_features}")

bad = audit.loc[features, "Mapping method"]
bad = bad[~bad.isin(valid_methods)]

if not bad.empty:
    sys.exit("Unresolved mapping entries:\n" + bad.to_string())

live = pd.read_csv(LIVE_FILE, low_memory=False)

# Build model inputs in precisely the training feature order.
X = pd.DataFrame(index=live.index)

for feature in features:
    source = audit.loc[feature, "Live CSV column"]

    if source not in live.columns:
        sys.exit(f"Live CSV column not found: {source}")

    X[feature] = pd.to_numeric(live[source], errors="coerce")

X = X.replace([np.inf, -np.inf], np.nan)

# Reject columns that have no numeric information at all.
empty = X.columns[X.isna().all()].tolist()
if empty:
    sys.exit(f"Features contain no usable values: {empty}")

print("Live flows:", len(X))
print("Candidate model features:", len(features))
print("Missing feature values:", int(X.isna().sum().sum()))

# This is only a pipeline smoke test.
pred = model.predict(X)
prob = model.predict_proba(X)[:, 1]

results = pd.DataFrame()

for column in [
    "src_ip", "dst_ip", "src_port", "dst_port",
    "protocol", "timestamp"
]:
    if column in live.columns:
        results[column] = live[column]

results["Prediction"] = np.where(
    pred == 1, "ATTACK", "BENIGN"
)
results["Attack probability"] = prob.round(5)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
results.to_csv(OUTPUT_FILE, index=False)

print("\nSmoke test complete.")
print("Prediction counts:")
print(results["Prediction"].value_counts().to_string())

print("\nFirst 10 results:")
print(results.head(10).to_string(index=False))

print("\nSaved:", OUTPUT_FILE)
print(
    "\nThese predictions are experimental only. Feature mappings and "
    "calculations have not been fully validated against an independent "
    "live-traffic ground truth."
)
