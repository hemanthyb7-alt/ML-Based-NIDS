from pathlib import Path

import numpy as np
import pandas as pd
import joblib

ROOT = Path.home() / "ml-nids"
LIVE_CSV = ROOT / "results/live/live_flows.csv"
AUDIT_CSV = ROOT / "results/live/feature_mapping_audit.csv"
MODEL_FILE = ROOT / "models/nids_python_candidate.joblib"
OUTPUT = ROOT / "results/live/live_features_candidate_units.csv"

if not LIVE_CSV.exists():
    raise SystemExit(f"Live CSV missing: {LIVE_CSV}")

if not AUDIT_CSV.exists():
    raise SystemExit(f"Feature mapping audit missing: {AUDIT_CSV}")

saved = joblib.load(MODEL_FILE)
features = saved["feature_columns"]
time_units = str(saved.get("time_units", "")).strip().lower()

if time_units not in {"seconds", "microseconds"}:
    raise SystemExit(
        f"Unknown model time units: {time_units!r}. "
        "Check the candidate model metadata before proceeding."
    )

audit = pd.read_csv(AUDIT_CSV)

valid_methods = {
    "exact",
    "normalised name",
    "known alias",
    "verified duplicate",
}

if audit["Model feature"].duplicated().any():
    raise SystemExit("Duplicate model-feature entries in audit.")

audit = audit.set_index("Model feature")
missing_audit = [f for f in features if f not in audit.index]

if missing_audit:
    raise SystemExit(f"Features missing from audit: {missing_audit}")

bad = audit.loc[features, "Mapping method"]
bad = bad[~bad.isin(valid_methods)]

if not bad.empty:
    raise SystemExit(
        "Some feature mappings are unresolved:\n" + bad.to_string()
    )

live = pd.read_csv(LIVE_CSV, low_memory=False)
prepared = pd.DataFrame(index=live.index)

for feature in features:
    source = audit.loc[feature, "Live CSV column"]

    if source not in live.columns:
        raise SystemExit(f"Source column not found: {source}")

    prepared[feature] = pd.to_numeric(
        live[source], errors="coerce"
    )

prepared = prepared.replace([np.inf, -np.inf], np.nan)

time_features = [
    "Flow Duration",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std",
    "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std",
    "Bwd IAT Max", "Bwd IAT Min",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

missing_time = [
    f for f in time_features if f in features and f not in prepared.columns
]

if missing_time:
    raise SystemExit(f"Missing time features: {missing_time}")

print("Captured flows:", len(prepared))
print("Candidate model features:", len(features))
print("Target model time units:", time_units)

if "Flow Duration" in prepared.columns:
    print("\nFlow Duration from live extractor (seconds):")
    print(prepared["Flow Duration"].head().to_string(index=False))

# Python CICFlowMeter outputs these time features in seconds.
# Convert only if the saved model explicitly expects microseconds.
if time_units == "microseconds":
    for feature in time_features:
        if feature in prepared.columns:
            prepared[feature] = prepared[feature] * 1_000_000

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
prepared.to_csv(OUTPUT, index=False)

print("\nPrepared CSV saved to:")
print(OUTPUT)
print("\nPreparation complete. This script does not make predictions.")
print(
    "Feature names and time units are checked, but equivalent feature "
    "calculations and live detection accuracy are not yet proven."
)
