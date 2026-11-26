from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path.home() / "ml-nids"
DATA_DIR = ROOT / "data/raw/MachineLearningCVE"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Limit the number of rows kept for each label in each CSV.
# This helps avoid loading the complete dataset into memory.
CAP_PER_LABEL = 10000
CHUNK_SIZE = 50000

files = sorted(DATA_DIR.rglob("*.csv"))

if not files:
    raise SystemExit(f"No CSV files found in {DATA_DIR}")

sampled_frames = []

for file in files:
    print(f"\nReading: {file.name}")
    selected = {}

    for chunk_number, chunk in enumerate(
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
            raise ValueError(f"No Label column found in {file.name}")

        chunk["_label_norm"] = (
            chunk[label_col].astype(str).str.strip().str.upper()
        )

        chunk = chunk[
            ~chunk["_label_norm"].isin({"", "NAN", "NONE"})
        ]

        for label, group in chunk.groupby("_label_norm", sort=False):
            if len(group) > CAP_PER_LABEL:
                group = group.sample(
                    n=CAP_PER_LABEL,
                    random_state=42 + chunk_number
                )

            previous = selected.get(label)

            if previous is not None:
                group = pd.concat(
                    [previous, group],
                    ignore_index=True
                )

            if len(group) > CAP_PER_LABEL:
                group = group.sample(
                    n=CAP_PER_LABEL,
                    random_state=1000 + chunk_number
                )

            selected[label] = group.reset_index(drop=True)

    for label, frame in selected.items():
        print(f"  {label}: sampled {len(frame)} rows")
        sampled_frames.append(frame)

# Combine the manageable samples from the CSV files.
data = pd.concat(sampled_frames, ignore_index=True)

# Binary labels: benign = 0, everything else = attack = 1.
y = (~data["_label_norm"].isin({"BENIGN", "NORMAL"})).astype(int)

# Remove labels and identifying metadata from model inputs.
excluded = {
    "label", "_label_norm", "timestamp", "flow id",
    "src ip", "dst ip", "source ip", "destination ip",
    "src addr", "dst addr", "source address", "destination address"
}

feature_cols = [
    c for c in data.columns
    if c.strip().lower() not in excluded
    and "timestamp" not in c.strip().lower()
    and not c.strip().lower().startswith("unnamed:")
]

# Convert feature columns to numbers.
X = data[feature_cols].apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)

# Remove columns that contain no usable numeric values.
empty_cols = X.columns[X.isna().all()].tolist()

if empty_cols:
    X = X.drop(columns=empty_cols)
    print("\nDropped unusable columns:", len(empty_cols))

if X.shape[1] == 0:
    raise SystemExit("No usable numeric features were found.")

if y.nunique() < 2:
    raise SystemExit("Both benign and attack records are required.")

print("\nSampled label counts:")
print(data["_label_norm"].value_counts().to_string())

print("\nTotal sampled rows:", len(data))
print("Numeric features used:", X.shape[1])
print("Benign rows:", int((y == 0).sum()))
print("Attack rows:", int((y == 1).sum()))

# Preliminary random split for the first baseline.
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

model = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
)

print("\nTraining Random Forest...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nClassification report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Benign", "Attack"],
    zero_division=0
))

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

false_positive_rate = fp / max(fp + tn, 1)
attack_recall = tp / max(tp + fn, 1)

print("Confusion matrix:")
print("[[TN, FP], [FN, TP]]")
print([[int(tn), int(fp)], [int(fn), int(tp)]])

print(f"\nFalse-positive rate: {false_positive_rate:.4f}")
print(f"Attack recall:       {attack_recall:.4f}")

# Save the model and the exact feature order.
model_path = MODEL_DIR / "baseline_nids.joblib"

joblib.dump({
    "model": model,
    "feature_columns": list(X.columns)
}, model_path)

print("\nModel saved to:", model_path)
print("Baseline training completed.")
