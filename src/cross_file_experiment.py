from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report

ROOT = Path.home() / "ml-nids"
DATA_DIR = ROOT / "data/raw/MachineLearningCVE"
RESULTS_DIR = ROOT / "results"

BENIGN = {"BENIGN", "NORMAL"}
TEST_TOKEN = "wednesday-workinghours"
MAX_PER_LABEL = 1500
CHUNK_SIZE = 50000

# --------------------------------------------------
# 1. Find the Wednesday capture file.
# --------------------------------------------------
files = sorted(DATA_DIR.rglob("*.csv"))
test_files = [
    f for f in files if TEST_TOKEN in f.name.lower()
]

if len(test_files) != 1:
    raise SystemExit(
        f"Expected one Wednesday file, found: {test_files}"
    )

test_file = test_files[0]
train_files = [f for f in files if f != test_file]

print("Test file:", test_file.name)
print("Training files:", len(train_files))


# --------------------------------------------------
# 2. Load a manageable sample from each file.
#    No records from Wednesday enter training.
# --------------------------------------------------
def load_sample(file):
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
            raise ValueError(f"Label column missing in {file.name}")

        chunk["_label"] = (
            chunk[label_col].astype(str).str.strip().str.upper()
        )

        for label, group in chunk.groupby("_label", sort=False):
            part = group.sample(
                n=min(100, len(group)),
                random_state=42 + chunk_no
            )

            if label in selected:
                selected[label] = pd.concat(
                    [selected[label], part],
                    ignore_index=True
                )
            else:
                selected[label] = part.reset_index(drop=True)

            if len(selected[label]) > MAX_PER_LABEL:
                selected[label] = selected[label].sample(
                    n=MAX_PER_LABEL,
                    random_state=42
                ).reset_index(drop=True)

    if not selected:
        raise ValueError(f"No labelled rows in {file.name}")

    frames = []

    for label, frame in selected.items():
        frame = frame.copy()
        frame["_label"] = label
        frame["_source_file"] = file.name
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


train_parts = []

for file in train_files:
    print("Reading training file:", file.name)
    train_parts.append(load_sample(file))

print("Reading held-out test file:", test_file.name)
train_data = pd.concat(train_parts, ignore_index=True)
test_data = load_sample(test_file)

train_labels = train_data["_label"]
test_labels = test_data["_label"]

print("\nTraining label counts:")
print(train_labels.value_counts().to_string())

print("\nWednesday test label counts:")
print(test_labels.value_counts().to_string())


# --------------------------------------------------
# 3. Prepare numeric features.
#    Exclude labels, timestamps, and identifiers.
# --------------------------------------------------
excluded = {
    "label", "_label", "_source_file",
    "timestamp", "flow id",
    "src ip", "dst ip",
    "source ip", "destination ip",
    "src addr", "dst addr",
    "source address", "destination address"
}

feature_cols = [
    c for c in train_data.columns
    if c in test_data.columns
    and c.lower() not in excluded
    and "timestamp" not in c.lower()
    and not c.lower().startswith("unnamed:")
]

X_train = train_data[feature_cols].apply(
    pd.to_numeric, errors="coerce"
)
X_test = test_data[feature_cols].apply(
    pd.to_numeric, errors="coerce"
)

X_train = X_train.replace([np.inf, -np.inf], np.nan)
X_test = X_test.replace([np.inf, -np.inf], np.nan)

# Feature selection uses training data only.
usable = X_train.columns[~X_train.isna().all()]
X_train = X_train[usable]
X_test = X_test[usable]

if X_train.shape[1] == 0:
    raise SystemExit("No usable numeric features found.")


# --------------------------------------------------
# 4. Separate training and benign calibration data.
#    Wednesday is never used for model fitting.
# --------------------------------------------------
benign_idx = np.flatnonzero(train_labels.isin(BENIGN).to_numpy())
attack_idx = np.flatnonzero((~train_labels.isin(BENIGN)).to_numpy())

if len(benign_idx) < 20 or len(attack_idx) < 2:
    raise SystemExit("Insufficient benign or attack training data.")

benign_fit_idx, benign_cal_idx = train_test_split(
    benign_idx, test_size=0.20, random_state=42
)

fit_idx = np.concatenate([benign_fit_idx, attack_idx])

y_fit = (
    ~train_labels.iloc[fit_idx].isin(BENIGN)
).astype(int)

y_test = (~test_labels.isin(BENIGN)).astype(int).to_numpy()

print("\nRows used for model training:", len(fit_idx))
print("Benign calibration rows:", len(benign_cal_idx))
print("Wednesday test rows:", len(test_data))
print("Numeric features:", X_train.shape[1])


# --------------------------------------------------
# 5. Train the supervised Random Forest baseline.
# --------------------------------------------------
rf = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
)

print("\nTraining Random Forest...")
rf.fit(X_train.iloc[fit_idx], y_fit)

rf_cal_pred = rf.predict(X_train.iloc[benign_cal_idx])
rf_pred = rf.predict(X_test)
rf_probability = rf.predict_proba(X_test)[:, 1]


# --------------------------------------------------
# 6. Train anomaly detector on benign flows only.
# --------------------------------------------------
imputer = SimpleImputer(strategy="median")

X_benign_fit = imputer.fit_transform(
    X_train.iloc[benign_fit_idx]
)
X_benign_cal = imputer.transform(
    X_train.iloc[benign_cal_idx]
)
X_test_imputed = imputer.transform(X_test)

iso = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

print("Training benign-only anomaly detector...")
iso.fit(X_benign_fit)

cal_scores = iso.decision_function(X_benign_cal)
test_scores = iso.decision_function(X_test_imputed)

# Select a threshold that keeps combined calibration
# false-positive rate at or below the 1% target.
target_fpr = 0.01
candidates = np.concatenate(([-np.inf], np.unique(cal_scores)))
valid = []

for candidate in candidates:
    cal_combined = (
        (rf_cal_pred == 1) | (cal_scores < candidate)
    )

    if np.mean(cal_combined) <= target_fpr:
        valid.append(candidate)

threshold = max(valid) if valid else -np.inf

cal_combined = (
    (rf_cal_pred == 1) | (cal_scores < threshold)
)

anomaly_flag = test_scores < threshold
combined_pred = (rf_pred == 1) | anomaly_flag

print("\nCalibration FPR:", f"{np.mean(cal_combined):.4f}")
print("Target calibration FPR:", f"{target_fpr:.2%}")
print("Selected anomaly threshold:", float(threshold))


# --------------------------------------------------
# 7. Report results on the entirely held-out file.
# --------------------------------------------------
benign_test = test_labels.isin(BENIGN).to_numpy()
attack_test = ~benign_test

def rate(pred, mask):
    return float(np.mean(pred[mask])) if mask.any() else float("nan")

print("\nRandom Forest classification report:")
print(classification_report(
    y_test,
    rf_pred,
    labels=[0, 1],
    target_names=["Benign", "Attack"],
    zero_division=0
))

print("False-positive rate on Wednesday benign traffic:")
print("  Random Forest:", f"{rate(rf_pred == 1, benign_test):.4f}")
print("  Combined:     ", f"{rate(combined_pred, benign_test):.4f}")

print("\nAttack detection rate on Wednesday:")
print("  Random Forest:", f"{rate(rf_pred == 1, attack_test):.4f}")
print("  Combined:     ", f"{rate(combined_pred, attack_test):.4f}")

training_attack_labels = set(
    train_labels[~train_labels.isin(BENIGN)].unique()
)

unseen_labels = sorted(
    set(test_labels[~test_labels.isin(BENIGN)].unique())
    - training_attack_labels
)

print("\nAttack labels absent from training:")
print(unseen_labels if unseen_labels else "None found")

print("\nDetection rate by Wednesday label:")
for label in sorted(test_labels.unique()):
    mask = (test_labels.to_numpy() == label)
    seen = label in training_attack_labels or label in BENIGN

    print(
        f"{label:30s} "
        f"records={int(mask.sum()):4d} "
        f"{'seen' if seen else 'UNSEEN LABEL':12s} "
        f"RF={rate(rf_pred == 1, mask):.3f} "
        f"Combined={rate(combined_pred, mask):.3f}"
    )


# --------------------------------------------------
# 8. Save predictions for further investigation.
# --------------------------------------------------
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

output = RESULTS_DIR / "cross_file_predictions.csv"

pd.DataFrame({
    "Source file": test_data["_source_file"],
    "Actual label": test_labels,
    "RF prediction": np.where(rf_pred == 1, "ATTACK", "BENIGN"),
    "RF attack probability": rf_probability,
    "Anomaly score": test_scores,
    "Anomaly flag": anomaly_flag,
    "Combined decision": np.where(
        combined_pred, "SUSPICIOUS", "BENIGN"
    )
}).to_csv(output, index=False)

print("\nResults saved to:", output)
print("Cross-file experiment complete.")
