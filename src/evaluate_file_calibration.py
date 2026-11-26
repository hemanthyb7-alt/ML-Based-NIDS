from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path.home() / "ml-nids"
DATA_DIR = ROOT / "data/raw/MachineLearningCVE"
MODEL_FILE = ROOT / "models/nids_python_candidate.joblib"
OUT_FILE = ROOT / "results/file_calibration_results.csv"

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
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
}

if not MODEL_FILE.exists():
    raise SystemExit("Candidate model missing. Train it first.")

saved = __import__("joblib").load(MODEL_FILE)
features = saved["feature_columns"]

if saved.get("time_units") != "seconds":
    raise SystemExit("Candidate model must use seconds for time features.")


def load_sample(file):
    selected = {}

    for chunk_no, chunk in enumerate(
        pd.read_csv(file, chunksize=CHUNK_SIZE, low_memory=False)
    ):
        chunk.columns = [
            str(c).strip().lstrip("\ufeff") for c in chunk.columns
        ]

        label_col = next(
            (c for c in chunk.columns if c.lower() == "label"), None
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
                random_state=42 + chunk_no,
            )

            old = selected.get(label)
            if old is not None:
                part = pd.concat([old, part], ignore_index=True)

            if len(part) > MAX_PER_LABEL_PER_FILE:
                part = part.sample(
                    n=MAX_PER_LABEL_PER_FILE, random_state=42
                )

            selected[label] = part.reset_index(drop=True)

    if not selected:
        raise ValueError(f"No labelled rows in {file.name}")

    return pd.concat(list(selected.values()), ignore_index=True)


def features_for(data):
    X = data.reindex(columns=features).apply(
        pd.to_numeric, errors="coerce"
    )
    X = X.replace([np.inf, -np.inf], np.nan)

    for col in TIME_FEATURES:
        if col in X.columns:
            X[col] = X[col] / 1_000_000

    return X


def choose_threshold(scores, target_fpr):
    """Choose a threshold using calibration benign scores only."""
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]

    if len(scores) == 0:
        return np.inf, float("nan")

    candidates = np.concatenate((np.unique(scores), [np.inf]))
    acceptable = [
        t for t in candidates
        if np.mean(scores >= t) <= target_fpr
    ]

    threshold = min(acceptable) if acceptable else np.inf
    calibration_fpr = float(np.mean(scores >= threshold))

    return float(threshold), calibration_fpr


def rate(pred, mask):
    return float(np.mean(pred[mask])) if np.any(mask) else float("nan")


files = sorted(DATA_DIR.rglob("*.csv"))
if len(files) < 3:
    raise SystemExit("At least three CSV files are required.")

print("Loading samples from CIC-IDS2017...")
samples = {}

for file in files:
    print("Reading:", file.name)
    samples[file.name] = load_sample(file)

names = list(samples)
rows = []
prediction_frames = []

for test_pos, test_name in enumerate(names):
    test_data = samples[test_name]

    # Rotate the calibration file, keeping it separate from both
    # the model-fitting files and the outer test file.
    calibration_name = None

    for offset in range(1, len(names)):
        candidate_name = names[(test_pos + offset) % len(names)]

        if candidate_name == test_name:
            continue

        candidate_data = samples[candidate_name]
        candidate_labels = candidate_data["_label_norm"]

        if int(candidate_labels.isin(BENIGN).sum()) >= 20:
            calibration_name = candidate_name
            break

    if calibration_name is None:
        print("Skipping:", test_name, "(no suitable calibration file)")
        continue

    fit_names = [
        n for n in names
        if n not in {test_name, calibration_name}
    ]

    train_data = pd.concat(
        [samples[n] for n in fit_names], ignore_index=True
    )
    calibration_data = samples[calibration_name]

    train_labels = train_data["_label_norm"].reset_index(drop=True)
    calibration_labels = (
        calibration_data["_label_norm"].reset_index(drop=True)
    )
    test_labels = test_data["_label_norm"].reset_index(drop=True)

    y_train = (~train_labels.isin(BENIGN)).astype(int).to_numpy()
    y_test = (~test_labels.isin(BENIGN)).astype(int).to_numpy()

    if len(np.unique(y_train)) < 2:
        print("Skipping:", test_name, "(training has one class)")
        continue

    X_train = features_for(train_data)
    X_cal = features_for(calibration_data)
    X_test = features_for(test_data)

    # Drop unusable features using training data only.
    usable = X_train.columns[~X_train.isna().all()]
    X_train = X_train[usable]
    X_cal = X_cal[usable]
    X_test = X_test[usable]

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
    )

    model.fit(X_train, y_train)

    # The calibration capture is never used to train the model.
    cal_benign = calibration_labels.isin(BENIGN).to_numpy()
    if not cal_benign.any():
        print("Skipping:", test_name, "(no benign calibration flows)")
        continue

    cal_scores = model.predict_proba(
        X_cal.loc[cal_benign]
    )[:, 1]

    threshold, calibration_fpr = choose_threshold(
        cal_scores, TARGET_FPR
    )

    # Test file is untouched until this final evaluation.
    test_scores = model.predict_proba(X_test)[:, 1]
    default_pred = test_scores >= 0.5
    calibrated_pred = test_scores >= threshold

    benign_test = test_labels.isin(BENIGN).to_numpy()
    attack_test = ~benign_test

    train_attack_labels = set(
        train_labels[~train_labels.isin(BENIGN)].unique()
    )
    unseen = (
        ~test_labels.isin(BENIGN)
        & ~test_labels.isin(train_attack_labels)
    ).to_numpy()

    auc = (
        roc_auc_score(y_test, test_scores)
        if len(np.unique(y_test)) == 2 else np.nan
    )
    ap = (
        average_precision_score(y_test, test_scores)
        if len(np.unique(y_test)) == 2 else np.nan
    )

    row = {
        "Test file": test_name,
        "Calibration file": calibration_name,
        "Training files": len(fit_names),
        "Test records": len(test_data),
        "Calibration threshold": threshold,
        "Calibration FPR (%)": 100 * calibration_fpr,
        "Default test FPR (%)": 100 * rate(default_pred, benign_test),
        "Calibrated test FPR (%)": 100 * rate(calibrated_pred, benign_test),
        "Default attack recall (%)": 100 * rate(default_pred, attack_test),
        "Calibrated attack recall (%)": 100 * rate(calibrated_pred, attack_test),
        "Unseen attack records": int(unseen.sum()),
        "Calibrated unseen recall (%)": 100 * rate(calibrated_pred, unseen),
        "ROC-AUC": auc,
        "Average precision": ap,
    }
    prediction_frames.append(pd.DataFrame({
        "Test file": test_name,
        "Calibration file": calibration_name,
        "Actual label": test_labels.to_numpy(),
        "Attack score": test_scores,
        "Default prediction": np.where(
            default_pred, "ATTACK", "BENIGN"
        ),
        "Calibrated prediction": np.where(
            calibrated_pred, "ATTACK", "BENIGN"
        ),
        "Calibrated threshold": threshold,
        "Unseen attack label": unseen
    }))

    rows.append(row)

    print(f"\nTest file: {test_name}")
    print(f"Calibration file: {calibration_name}")
    print(f"Calibration FPR: {100 * calibration_fpr:.2f}%")
    print(f"Test FPR at 0.5: {row['Default test FPR (%)']:.2f}%")
    print(f"Calibrated test FPR: {row['Calibrated test FPR (%)']:.2f}%")
    print(f"Default attack recall: {row['Default attack recall (%)']:.2f}%")
    print(f"Calibrated attack recall: {row['Calibrated attack recall (%)']:.2f}%")
    print(f"ROC-AUC: {auc:.4f}" if np.isfinite(auc) else "ROC-AUC: N/A")

if not rows:
    raise SystemExit("No valid folds completed.")

result = pd.DataFrame(rows)
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUT_FILE, index=False)

prediction_path = ROOT / "results/file_calibration_predictions.csv"
pd.concat(prediction_frames, ignore_index=True).to_csv(
    prediction_path, index=False
)
print("Per-flow predictions saved:", prediction_path)

print("\nFILE-BASED CALIBRATION RESULTS")
print(result.round(4).to_string(index=False))
print("\nSaved:", OUT_FILE)
print(
    "\nThe target FPR applies only to the separate calibration file. "
    "A different test file can still have a much higher FPR."
)
