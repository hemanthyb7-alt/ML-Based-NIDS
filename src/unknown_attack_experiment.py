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
RESULTS = ROOT / "results"

HELD_OUT = "DOS GOLDENEYE"
BENIGN = {"BENIGN", "NORMAL"}

frames = []

# Read manageable samples from all CSV files.
for file in sorted(DATA_DIR.rglob("*.csv")):
    print("Reading:", file.name)
    sampled = {}

    for chunk_no, chunk in enumerate(
        pd.read_csv(file, chunksize=50000, low_memory=False)
    ):
        chunk.columns = [
            str(c).strip().lstrip("\ufeff") for c in chunk.columns
        ]

        label_col = next(
            (c for c in chunk.columns if c.lower() == "label"), None
        )
        if label_col is None:
            continue

        chunk["_label"] = (
            chunk[label_col].astype(str).str.strip().str.upper()
        )

        for label, group in chunk.groupby("_label"):
            # Sample across chunks to limit memory usage.
            part = group.sample(
                n=min(100, len(group)),
                random_state=42 + chunk_no
            )

            sampled.setdefault(label, []).append(part)

    for label, parts in sampled.items():
        group = pd.concat(parts, ignore_index=True)
        if len(group) > 1500:
            group = group.sample(n=1500, random_state=42)
        frames.append(group)

if not frames:
    raise SystemExit("No labelled CSV data found.")

data = pd.concat(frames, ignore_index=True)
labels = data["_label"]

if not (labels == HELD_OUT).any():
    raise SystemExit(
        f"{HELD_OUT} was not found. Check the exact dataset label."
    )

# Remove labels, timestamps and identifying columns from features.
excluded = {
    "label", "_label", "timestamp", "flow id",
    "src ip", "dst ip", "source ip", "destination ip",
    "src addr", "dst addr"
}

feature_cols = [
    c for c in data.columns
    if c.lower() not in excluded
    and "timestamp" not in c.lower()
    and not c.lower().startswith("unnamed:")
]

X = data[feature_cols].apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna(axis=1, how="all")

benign_idx = np.flatnonzero(labels.isin(BENIGN).to_numpy())
held_idx = np.flatnonzero((labels == HELD_OUT).to_numpy())

if len(benign_idx) < 10 or len(held_idx) == 0:
    raise SystemExit("Not enough benign or withheld attack records.")

# Separate benign training, calibration and test records.
benign_train, remaining = train_test_split(
    benign_idx, test_size=0.4, random_state=42
)
benign_cal, benign_test = train_test_split(
    remaining, test_size=0.5, random_state=43
)

train_idx = list(benign_train)
test_idx = list(benign_test) + list(held_idx)

# Train RF on other attack types, never on DoS GoldenEye.
for label in labels.unique():
    if label in BENIGN or label == HELD_OUT:
        continue

    idx = np.flatnonzero((labels == label).to_numpy())
    if len(idx) < 2:
        train_idx.extend(idx)
        continue

    tr, te = train_test_split(
        idx, test_size=0.3, random_state=42
    )
    train_idx.extend(tr)
    test_idx.extend(te)

train_idx = np.asarray(train_idx, dtype=int)
test_idx = np.asarray(test_idx, dtype=int)

y_train = (~labels.iloc[train_idx].isin(BENIGN)).astype(int)
y_test = (~labels.iloc[test_idx].isin(BENIGN)).astype(int)
test_labels = labels.iloc[test_idx].reset_index(drop=True)

print("\nSampled labels:")
print(labels.value_counts().to_string())
print("\nTraining rows:", len(train_idx))
print("Testing rows:", len(test_idx))
print("Withheld DoS GoldenEye rows:", len(held_idx))
print("Features:", X.shape[1])

# Baseline: supervised Random Forest.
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
rf.fit(X.iloc[train_idx], y_train)
rf_pred = rf.predict(X.iloc[test_idx])

# Anomaly detector: train using benign traffic only.
imputer = SimpleImputer(strategy="median")
X_normal_train = imputer.fit_transform(X.iloc[benign_train])
X_normal_cal = imputer.transform(X.iloc[benign_cal])
X_test = imputer.transform(X.iloc[test_idx])

iso = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)
iso.fit(X_normal_train)

# Calibrate the combined detector on separate benign data.
cal_scores = iso.decision_function(X_normal_cal)
rf_cal_pred = rf.predict(X.iloc[benign_cal])

target_fpr = 0.01
candidate_thresholds = np.concatenate(
    ([-np.inf], np.unique(cal_scores))
)

valid_thresholds = []

for candidate in candidate_thresholds:
    calibration_combined = (
        (rf_cal_pred == 1) | (cal_scores < candidate)
    )
    calibration_fpr = float(np.mean(calibration_combined))

    if calibration_fpr <= target_fpr:
        valid_thresholds.append(candidate)

if valid_thresholds:
    threshold = max(valid_thresholds)
else:
    threshold = -np.inf
    print(
        "Warning: Random Forest alone exceeds the calibration "
        "false-positive target. The anomaly detector is disabled "
        "for this target."
    )

calibration_combined = (
    (rf_cal_pred == 1) | (cal_scores < threshold)
)

print(
    "Calibration combined false-positive rate:",
    f"{np.mean(calibration_combined):.4f}"
)
print("Target false-positive rate:", f"{target_fpr:.2%}")

scores = iso.decision_function(X_test)

# Compare preselected false-positive budgets.
benign_test_mask = test_labels.isin(BENIGN).to_numpy()
held_mask = (test_labels == HELD_OUT).to_numpy()

candidates = np.concatenate(([-np.inf], np.unique(cal_scores)))

print("\\nThreshold sweep:")
print("Target | Calibration FPR | Test FPR | GoldenEye recall")

for budget in [0.005, 0.01, 0.02, 0.05]:
    valid = []

    for candidate in candidates:
        cal_prediction = (
            (rf_cal_pred == 1) | (cal_scores < candidate)
        )

        if float(np.mean(cal_prediction)) <= budget:
            valid.append(candidate)

    selected = max(valid) if valid else -np.inf

    cal_prediction = (
        (rf_cal_pred == 1) | (cal_scores < selected)
    )
    test_prediction = (
        (rf_pred == 1) | (scores < selected)
    )

    calibration_fpr = float(np.mean(cal_prediction))
    test_fpr = (
        float(np.mean(test_prediction[benign_test_mask]))
        if benign_test_mask.any() else float("nan")
    )
    goldeneye_recall = (
        float(np.mean(test_prediction[held_mask]))
        if held_mask.any() else float("nan")
    )

    print(
        f"{budget:.1%} | {calibration_fpr:.2%} | "
        f"{test_fpr:.2%} | {goldeneye_recall:.2%}"
    )

anomaly = scores < threshold

# Combined decision: known attack OR suspicious anomaly.
combined = (rf_pred == 1) | anomaly

benign_test_mask = test_labels.isin(BENIGN).to_numpy()
held_mask = (test_labels == HELD_OUT).to_numpy()

def rate(pred, mask):
    return float(np.mean(pred[mask])) if mask.any() else float("nan")

print("\nRandom Forest report:")
print(classification_report(
    y_test, rf_pred,
    labels=[0, 1],
    target_names=["Benign", "Attack"],
    zero_division=0
))

print("False-positive rate on benign test:")
print("  Random Forest:", round(rate(rf_pred == 1, benign_test_mask), 4))
print("  Combined:     ", round(rate(combined, benign_test_mask), 4))

print("\nHeld-out DoS GoldenEye detection rate:")
print("  Random Forest:", round(rate(rf_pred == 1, held_mask), 4))
print("  Combined:     ", round(rate(combined, held_mask), 4))

print("\nAnomaly threshold:", round(float(threshold), 6))

RESULTS.mkdir(parents=True, exist_ok=True)
pd.DataFrame({
    "Actual label": test_labels,
    "RF prediction": np.where(rf_pred == 1, "ATTACK", "BENIGN"),
    "Anomaly score": scores,
    "Anomaly flag": anomaly,
    "Combined decision": np.where(combined, "SUSPICIOUS", "BENIGN")
}).to_csv(RESULTS / "unknown_attack_experiment.csv", index=False)

print("\nSaved:", RESULTS / "unknown_attack_experiment.csv")
