from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, IsolationForest

ROOT = Path.home() / "ml-nids"
DATA_DIR = ROOT / "data/raw/MachineLearningCVE"
RESULTS_DIR = ROOT / "results"

BENIGN = {"BENIGN", "NORMAL"}
CHUNK_SIZE = 50000
SAMPLE_PER_CHUNK = 100
MAX_PER_LABEL = 1000
TARGET_FPR = 0.01


def load_sample(file):
    """Read a manageable, reproducible sample from one CSV."""
    selected = {}

    for chunk_no, chunk in enumerate(
        pd.read_csv(file, chunksize=CHUNK_SIZE, low_memory=False)
    ):
        chunk.columns = [
            str(c).strip().lstrip("\ufeff") for c in chunk.columns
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

        for label, group in chunk.groupby("_label_norm", sort=False):
            part = group.sample(
                n=min(SAMPLE_PER_CHUNK, len(group)),
                random_state=42 + chunk_no
            )

            if label in selected:
                selected[label] = pd.concat(
                    [selected[label], part], ignore_index=True
                )
            else:
                selected[label] = part.reset_index(drop=True)

            if len(selected[label]) > MAX_PER_LABEL:
                selected[label] = selected[label].sample(
                    n=MAX_PER_LABEL,
                    random_state=42
                ).reset_index(drop=True)

    if not selected:
        raise ValueError(f"No labelled records found in {file.name}")

    frames = []

    for label, group in selected.items():
        group = group.copy()
        group["_label_norm"] = label
        group["_source_file"] = file.name
        frames.append(group)

    return pd.concat(frames, ignore_index=True)


files = sorted(DATA_DIR.rglob("*.csv"))

if len(files) < 2:
    raise SystemExit("At least two CSV files are required.")

print("Loading CSV samples...")

samples = {}

for file in files:
    print("Reading:", file.name)
    samples[file.name] = load_sample(file)

summaries = []
all_predictions = []

for test_name in samples:
    print("\n" + "=" * 65)
    print("TEST FILE:", test_name)

    train_parts = [
        samples[name]
        for name in samples
        if name != test_name
    ]

    train_data = pd.concat(train_parts, ignore_index=True)
    test_data = samples[test_name].copy()

    train_labels = train_data["_label_norm"].reset_index(drop=True)
    test_labels = test_data["_label_norm"].reset_index(drop=True)

    # Exclude labels, timestamps, and identifying metadata.
    excluded = {
        "label", "_label_norm", "_source_file", "timestamp",
        "flow id", "src ip", "dst ip",
        "source ip", "destination ip",
        "src addr", "dst addr", "source address", "destination address"
    }

    feature_cols = [
        c for c in train_data.columns
        if c in test_data.columns
        and c.strip().lower() not in excluded
        and "timestamp" not in c.strip().lower()
        and not c.strip().lower().startswith("unnamed:")
    ]

    X_train = train_data[feature_cols].apply(
        pd.to_numeric, errors="coerce"
    )
    X_test = test_data[feature_cols].apply(
        pd.to_numeric, errors="coerce"
    )

    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)

    # Remove columns unusable in this training fold.
    usable = X_train.columns[~X_train.isna().all()]
    X_train = X_train[usable]
    X_test = X_test.reindex(columns=usable)

    benign_idx = np.flatnonzero(train_labels.isin(BENIGN).to_numpy())
    attack_idx = np.flatnonzero((~train_labels.isin(BENIGN)).to_numpy())

    if len(benign_idx) < 20 or len(attack_idx) < 2:
        print("Skipping: insufficient training records.")
        continue

    # Keep a separate benign calibration set.
    benign_fit, benign_cal = train_test_split(
        benign_idx, test_size=0.20, random_state=42
    )

    fit_idx = np.concatenate([benign_fit, attack_idx])

    y_fit = (
        ~train_labels.iloc[fit_idx].isin(BENIGN)
    ).astype(int)

    rf = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )
    )

    rf.fit(X_train.iloc[fit_idx], y_fit)

    # Calibrate Random Forest using benign calibration data only.
    rf_cal_prob = rf.predict_proba(
        X_train.iloc[benign_cal]
    )[:, 1]
    rf_test_prob = rf.predict_proba(X_test)[:, 1]

    # Standard Random Forest threshold for comparison.
    rf_default_pred = rf_test_prob >= 0.5

    rf_fpr_budget = 0.005
    rf_candidates = np.concatenate(
        ([np.inf], np.unique(rf_cal_prob))
    )

    rf_valid = [
        t for t in rf_candidates
        if np.mean(rf_cal_prob >= t) <= rf_fpr_budget
    ]

    rf_threshold = min(rf_valid) if rf_valid else np.inf
    rf_cal = rf_cal_prob >= rf_threshold
    rf_pred = rf_test_prob >= rf_threshold

    print(
        "RF calibration false-positive rate:",
        f"{np.mean(rf_cal):.2%}"
    )

    # Fit anomaly detector only on benign training records.
    iso_imputer = SimpleImputer(strategy="median")

    X_benign_fit = iso_imputer.fit_transform(
        X_train.iloc[benign_fit]
    )
    X_benign_cal = iso_imputer.transform(
        X_train.iloc[benign_cal]
    )
    X_test_iso = iso_imputer.transform(X_test)

    iso = IsolationForest(
        n_estimators=100,
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )
    iso.fit(X_benign_fit)

    cal_scores = iso.decision_function(X_benign_cal)
    test_scores = iso.decision_function(X_test_iso)

    # Calibrate the combined detector on benign calibration data.
    combined_target_fpr = 0.01

    candidates = np.concatenate(
        ([-np.inf], np.unique(cal_scores))
    )
    valid = []

    for candidate in candidates:
        cal_combined = (
            rf_cal | (cal_scores < candidate)
        )

        if float(np.mean(cal_combined)) <= combined_target_fpr:
            valid.append(candidate)

    threshold = max(valid) if valid else -np.inf

    calibrated_combined = rf_cal | (cal_scores < threshold)

    print(
        "Combined calibration false-positive rate:",
        f"{np.mean(calibrated_combined):.2%}"
    )

    combined_pred = rf_pred | (test_scores < threshold)

    is_benign = test_labels.isin(BENIGN).to_numpy()
    is_attack = ~is_benign

    training_attack_labels = set(
        train_labels[~train_labels.isin(BENIGN)].unique()
    )

    unseen_mask = np.array([
        label not in BENIGN and label not in training_attack_labels
        for label in test_labels
    ])

    def rate(pred, mask):
        if not mask.any():
            return float("nan")
        return float(np.mean(pred[mask]))

    # Compare standard RF, calibrated RF, and combined detector.
    default_rf_fpr = rate(rf_default_pred, is_benign)
    default_rf_recall = rate(rf_default_pred, is_attack)

    rf_fpr = rate(rf_pred == 1, is_benign)
    combined_fpr = rate(combined_pred, is_benign)
    rf_recall = rate(rf_pred == 1, is_attack)
    combined_recall = rate(combined_pred, is_attack)
    unknown_recall = rate(combined_pred, unseen_mask)

    print("Test rows:", len(test_data))
    print("Features:", len(usable))
    print("Attack labels absent from training:",
          sorted(set(test_labels[unseen_mask])))
    print(f"RF benign false-positive rate: {rf_fpr:.2%}")
    print(f"Combined benign false-positive rate: {combined_fpr:.2%}")
    print(f"RF attack detection rate: {rf_recall:.2%}")
    print(f"Combined attack detection rate: {combined_recall:.2%}")
    print(f"Combined unseen-label detection rate: {unknown_recall:.2%}")

    summaries.append({
        "Test file": test_name,
        "Test rows": len(test_data),
        "Unseen attack rows": int(unseen_mask.sum()),
        "Default RF false-positive rate": default_rf_fpr,
        "Calibrated RF false-positive rate": rf_fpr,
        "Combined false-positive rate": combined_fpr,
        "Default RF attack recall": default_rf_recall,
        "Calibrated RF attack recall": rf_recall,
        "Combined attack recall": combined_recall,
        "Combined unseen-label recall": unknown_recall
    })

    all_predictions.append(pd.DataFrame({
        "Test file": test_name,
        "Actual label": test_labels,
        "RF attack probability": rf_test_prob,
        "RF default prediction": np.where(
            rf_default_pred, "ATTACK", "BENIGN"
        ),
        "RF prediction": np.where(
            rf_pred, "ATTACK", "BENIGN"
        ),
        "Combined decision": np.where(
            combined_pred, "SUSPICIOUS", "BENIGN"
        ),
        "Anomaly score": test_scores,
        "Anomaly threshold": threshold,
        "RF calibrated threshold": rf_threshold
    }))


RESULTS_DIR.mkdir(parents=True, exist_ok=True)

summary_df = pd.DataFrame(summaries)
summary_path = RESULTS_DIR / "leave_one_file_out_summary.csv"
summary_df.to_csv(summary_path, index=False)

if all_predictions:
    prediction_path = RESULTS_DIR / "leave_one_file_out_predictions.csv"
    pd.concat(all_predictions, ignore_index=True).to_csv(
        prediction_path, index=False
    )
    print("\nPredictions saved:", prediction_path)

print("\nFINAL CROSS-FILE SUMMARY")
print(summary_df.round(4).to_string(index=False))
print("\nSummary saved:", summary_path)
