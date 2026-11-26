from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path.home() / "ml-nids"
DATA_DIR = ROOT / "data/raw/MachineLearningCVE"
MODEL_FILE = ROOT / "models/nids_python_candidate.joblib"
OUT_FILE = ROOT / "results/python_candidate_calibrated.csv"

BENIGN = {"BENIGN", "NORMAL"}
TARGET_FPR = 0.01
CHUNK_SIZE = 50000
SAMPLE_PER_CHUNK = 100
MAX_PER_LABEL_PER_FILE = 1000

TIME_FEATURES = {
    "Flow Duration",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std",
    "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std",
    "Bwd IAT Max", "Bwd IAT Min",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min"
}

if not MODEL_FILE.exists():
    raise SystemExit("Candidate model missing. Train it first.")

candidate = joblib.load(MODEL_FILE)
features = candidate["feature_columns"]

if candidate.get("time_units") != "seconds":
    raise SystemExit("Unexpected time-unit configuration.")

def load_sample(file):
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

        chunk = chunk[
            ~chunk["_label_norm"].isin({"", "NAN", "NONE"})
        ]

        for label, group in chunk.groupby("_label_norm", sort=False):
            part = group.sample(
                n=min(SAMPLE_PER_CHUNK, len(group)),
                random_state=42 + chunk_no
            )

            previous = selected.get(label)
            if previous is not None:
                part = pd.concat([previous, part], ignore_index=True)

            if len(part) > MAX_PER_LABEL_PER_FILE:
                part = part.sample(
                    n=MAX_PER_LABEL_PER_FILE, random_state=42
                )

            selected[label] = part.reset_index(drop=True)

    if not selected:
        raise ValueError(f"No labelled records found in {file.name}")

    return pd.concat(list(selected.values()), ignore_index=True)


def rate(flags, mask):
    return float(np.mean(flags[mask])) if mask.any() else float("nan")


files = sorted(DATA_DIR.rglob("*.csv"))
if len(files) < 2:
    raise SystemExit("At least two CSV files are required.")

samples = {}
for file in files:
    print("Loading:", file.name)
    samples[file.name] = load_sample(file)

rows = []

for test_name, test_data in samples.items():
    print("\nEvaluating:", test_name)

    train_data = pd.concat(
        [data for name, data in samples.items() if name != test_name],
        ignore_index=True
    )

    train_labels = train_data["_label_norm"].reset_index(drop=True)
    test_labels = test_data["_label_norm"].reset_index(drop=True)

    X_train = train_data.reindex(columns=features).apply(
        pd.to_numeric, errors="coerce"
    )
    X_test = test_data.reindex(columns=features).apply(
        pd.to_numeric, errors="coerce"
    )

    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)

    # Convert benchmark time features from microseconds to seconds.
    for feature in TIME_FEATURES:
        if feature in X_train.columns:
            X_train[feature] = X_train[feature] / 1_000_000
            X_test[feature] = X_test[feature] / 1_000_000

    X_train = X_train.dropna(axis=1, how="all")
    X_test = X_test.reindex(columns=X_train.columns)

    y_train = (~train_labels.isin(BENIGN)).astype(int).to_numpy()
    y_test = (~test_labels.isin(BENIGN)).astype(int).to_numpy()

    if len(np.unique(y_train)) < 2:
        print("Skipping: insufficient training classes.")
        continue

    # Use a validation split drawn exclusively from training files.
    indices = np.arange(len(train_data))
    fit_idx, val_idx = train_test_split(
        indices,
        test_size=0.20,
        random_state=42,
        stratify=y_train
    )

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )
    )

    model.fit(X_train.iloc[fit_idx], y_train[fit_idx])

    # Calibrate using benign validation records only.
    validation_benign = y_train[val_idx] == 0
    if not validation_benign.any():
        print("Skipping: no benign calibration records.")
        continue

    val_scores = model.predict_proba(
        X_train.iloc[val_idx[validation_benign]]
    )[:, 1]

    # Select the lowest threshold meeting the target calibration FPR.
    candidates = np.concatenate((np.unique(val_scores), [np.inf]))
    acceptable = [
        t for t in candidates
        if np.mean(val_scores >= t) <= TARGET_FPR
    ]
    threshold = min(acceptable) if acceptable else np.inf
    validation_fpr = float(np.mean(val_scores >= threshold))

    # The held-out test file is used only for evaluation.
    test_scores = model.predict_proba(X_test)[:, 1]

    default_pred = test_scores >= 0.5
    calibrated_pred = test_scores >= threshold

    benign_mask = test_labels.isin(BENIGN).to_numpy()
    attack_mask = ~benign_mask

    train_attack_labels = set(
        train_labels[~train_labels.isin(BENIGN)].unique()
    )
    unseen_mask = (
        ~test_labels.isin(BENIGN)
        & ~test_labels.isin(train_attack_labels)
    ).to_numpy()

    if len(np.unique(y_test)) == 2:
        auc = roc_auc_score(y_test, test_scores)
        ap = average_precision_score(y_test, test_scores)
    else:
        auc = float("nan")
        ap = float("nan")

    row = {
        "Test file": test_name,
        "Test records": len(test_data),
        "Calibration threshold": threshold,
        "Calibration benign FPR (%)": 100 * validation_fpr,
        "Test benign FPR default (%)": 100 * rate(default_pred, benign_mask),
        "Test benign FPR calibrated (%)": 100 * rate(calibrated_pred, benign_mask),
        "Default attack recall (%)": 100 * rate(default_pred, attack_mask),
        "Calibrated attack recall (%)": 100 * rate(calibrated_pred, attack_mask),
        "Unseen attack records": int(unseen_mask.sum()),
        "Default unseen recall (%)": 100 * rate(default_pred, unseen_mask),
        "Calibrated unseen recall (%)": 100 * rate(calibrated_pred, unseen_mask),
        "ROC-AUC": auc,
        "Average precision": ap
    }

    rows.append(row)

    print("Selected threshold:", threshold)
    print("Calibration benign FPR:", f"{100 * validation_fpr:.2f}%")
    print("Test benign FPR, default:", f"{row['Test benign FPR default (%)']:.2f}%")
    print("Test benign FPR, calibrated:", f"{row['Test benign FPR calibrated (%)']:.2f}%")
    print("Default attack recall:", f"{row['Default attack recall (%)']:.2f}%")
    print("Calibrated attack recall:", f"{row['Calibrated attack recall (%)']:.2f}%")
    print("Default unseen recall:", f"{row['Default unseen recall (%)']:.2f}%")
    print("Calibrated unseen recall:", f"{row['Calibrated unseen recall (%)']:.2f}%")

if not rows:
    raise SystemExit("No evaluation folds completed.")

result = pd.DataFrame(rows)
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUT_FILE, index=False)

print("\nCALIBRATED CANDIDATE SUMMARY")
print(result.round(4).to_string(index=False))
print("\nSaved:", OUT_FILE)
print(
    "\nThe 1% target applies only to benign validation data. "
    "Held-out file results may differ."
)
