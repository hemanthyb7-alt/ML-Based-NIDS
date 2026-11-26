from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline

ROOT = Path.home() / "ml-nids"
DATA_DIR = ROOT / "data/raw/MachineLearningCVE"
MODEL_DIR = ROOT / "models"

BASELINE_PATH = MODEL_DIR / "baseline_nids.joblib"
OUTPUT_PATH = MODEL_DIR / "nids_python_candidate.joblib"

CHUNK_SIZE = 50000
SAMPLE_PER_LABEL_PER_CHUNK = 100
CAP_PER_LABEL_PER_FILE = 1000

BENIGN = {"BENIGN", "NORMAL"}

# Exclude features whose definitions are not sufficiently
# aligned with the Python extractor, plus a duplicate feature.
EXCLUDED_FEATURES = {
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
    "Fwd Header Length.1",
}

# In CIC-IDS2017, these time features use microseconds.
# The Python extractor supplies these values in seconds.
TIME_FEATURES = {
    "Flow Duration",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min",
}

if not BASELINE_PATH.exists():
    raise SystemExit("Existing baseline model metadata not found.")

baseline = joblib.load(BASELINE_PATH)
original_features = baseline["feature_columns"]

features = [
    c for c in original_features
    if c not in EXCLUDED_FEATURES
]

if not set(TIME_FEATURES).issubset(features):
    raise SystemExit("Some expected time features are missing.")

frames = []
files = sorted(DATA_DIR.rglob("*.csv"))

if not files:
    raise SystemExit(f"No CSV files found in {DATA_DIR}")

# Sample each label within each file to limit memory use.
for file in files:
    print(f"\nReading: {file.name}")
    selected = {}

    for chunk_no, chunk in enumerate(
        pd.read_csv(file, chunksize=CHUNK_SIZE, low_memory=False)
    ):
        chunk.columns = [
            str(c).strip().lstrip("\ufeff")
            for c in chunk.columns
        ]

        label_col = next(
            (c for c in chunk.columns if c.lower() == "label"),
            None
        )

        if label_col is None:
            raise ValueError(f"No Label column in {file.name}")

        chunk["_label_norm"] = (
            chunk[label_col].astype(str).str.strip().str.upper()
        )

        chunk = chunk[
            ~chunk["_label_norm"].isin({"", "NAN", "NONE"})
        ]

        for label, group in chunk.groupby("_label_norm", sort=False):
            sample = group.sample(
                n=min(SAMPLE_PER_LABEL_PER_CHUNK, len(group)),
                random_state=42 + chunk_no
            )

            # Keep only columns used for training and the label.
            keep = [c for c in features if c in sample.columns]
            sample = sample[keep + ["_label_norm"]]

            previous = selected.get(label)

            if previous is not None:
                sample = pd.concat(
                    [previous, sample], ignore_index=True
                )

            if len(sample) > CAP_PER_LABEL_PER_FILE:
                sample = sample.sample(
                    n=CAP_PER_LABEL_PER_FILE,
                    random_state=42
                )

            selected[label] = sample.reset_index(drop=True)

    for label, sample in selected.items():
        print(f"  {label}: {len(sample)} sampled rows")
        frames.append(sample)

data = pd.concat(frames, ignore_index=True)

# Create the binary target.
labels = data["_label_norm"]
y = (~labels.isin(BENIGN)).astype(int)

# Use exactly the same model feature order for every record.
X = data.reindex(columns=features).apply(
    pd.to_numeric, errors="coerce"
)

X = X.replace([np.inf, -np.inf], np.nan)

empty = X.columns[X.isna().all()].tolist()

if empty:
    raise SystemExit(
        "These features have no valid training values:\n"
        + "\n".join(empty)
    )

# Convert training time features from microseconds to seconds.
for feature in TIME_FEATURES:
    X[feature] = X[feature] / 1_000_000

if y.nunique() != 2:
    raise SystemExit("Training data must include benign and attack records.")

print("\nTraining summary")
print("Sampled rows:", len(X))
print("Benign rows:", int((y == 0).sum()))
print("Attack rows:", int((y == 1).sum()))
print("Features used:", len(features))
print("Excluded features:", sorted(EXCLUDED_FEATURES))

model = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
)

print("\nTraining new candidate model...")
model.fit(X, y)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(
    {
        "model": model,
        "feature_columns": features,
        "time_units": "seconds",
        "excluded_features": sorted(EXCLUDED_FEATURES),
        "training_sample_rows": len(X),
        "purpose": (
            "Experimental Python CICFlowMeter-aligned candidate; "
            "not yet validated for production use."
        )
    },
    OUTPUT_PATH
)

print("\nCandidate model saved to:")
print(OUTPUT_PATH)
print("Existing baseline model was not modified.")
