from pathlib import Path
import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path.home() / "ml-nids"
DATA_DIR = ROOT / "data/raw/MachineLearningCVE"
MODEL_FILE = ROOT / "models/nids_python_candidate.joblib"
OUT = Path(os.environ.get("NIDS_OUT", str(ROOT / "results/model_comparison.csv")))

BENIGN = {"BENIGN", "NORMAL"}
TARGET_FPR = 0.01
CHUNK_SIZE = 50000
PER_CHUNK = 100
MAX_PER_LABEL = 1000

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

saved = joblib.load(MODEL_FILE)
FEATURES = saved["feature_columns"]

def load_sample(file, seed=42):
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
            raise ValueError(f"Missing label in {file.name}")

        chunk["_label"] = (
            chunk[label_col].astype(str).str.strip().str.upper()
        )
        chunk = chunk[~chunk["_label"].isin({"", "NAN", "NONE"})]

        for label, group in chunk.groupby("_label", sort=False):
            part = group.sample(
                n=min(PER_CHUNK, len(group)),
                random_state=seed + chunk_no
            )
            previous = selected.get(label)
            if previous is not None:
                part = pd.concat([previous, part], ignore_index=True)
            if len(part) > MAX_PER_LABEL:
                part = part.sample(n=MAX_PER_LABEL, random_state=seed)
            selected[label] = part.reset_index(drop=True)

    if not selected:
        raise ValueError(f"No labelled rows in {file.name}")

    return pd.concat(list(selected.values()), ignore_index=True)


def make_X(df):
    X = df.reindex(columns=FEATURES).apply(
        pd.to_numeric, errors="coerce"
    )
    X = X.replace([np.inf, -np.inf], np.nan)

    for feature in TIME_FEATURES:
        if feature in X.columns:
            X[feature] = X[feature] / 1_000_000

    return X


def choose_threshold(scores):
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]
    candidates = np.concatenate((np.unique(scores), [np.inf]))
    acceptable = [
        threshold for threshold in candidates
        if np.mean(scores >= threshold) <= TARGET_FPR
    ]
    threshold = min(acceptable) if acceptable else np.inf
    return float(threshold)


def rate(pred, mask):
    return float(np.mean(pred[mask])) if mask.any() else float("nan")


files = sorted(DATA_DIR.rglob("*.csv"))
if len(files) < 3:
    raise SystemExit("At least three CSV files are required.")

print("Loading datasets...")
SEED = int(os.environ.get("NIDS_SEED", "42"))
samples = {
    file.name: load_sample(file, seed=SEED)
    for file in files
}
names = list(samples)

algorithms = {
    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=-1
    ),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=150,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    )
}

rows = []
prediction_frames = []

for test_pos, test_name in enumerate(names):
    test_data = samples[test_name]

    # Select a separate calibration capture file.
    calibration_name = None
    for offset in range(1, len(names)):
        name = names[(test_pos + offset) % len(names)]
        if name == test_name:
            continue
        labels = samples[name]["_label"]
        if labels.isin(BENIGN).sum() >= 20:
            calibration_name = name
            break

    if calibration_name is None:
        continue

    train_data = pd.concat([
        data for name, data in samples.items()
        if name not in {test_name, calibration_name}
    ], ignore_index=True)

    train_labels = train_data["_label"].reset_index(drop=True)
    cal_data = samples[calibration_name]
    cal_labels = cal_data["_label"].reset_index(drop=True)
    test_labels = test_data["_label"].reset_index(drop=True)

    y_train = (~train_labels.isin(BENIGN)).astype(int).to_numpy()
    y_test = (~test_labels.isin(BENIGN)).astype(int).to_numpy()

    if len(np.unique(y_train)) < 2:
        continue

    X_train = make_X(train_data)
    X_cal = make_X(cal_data)
    X_test = make_X(test_data)

    # Remove unusable columns based only on training data.
    usable = X_train.columns[~X_train.isna().all()]
    X_train = X_train[usable]
    X_cal = X_cal[usable]
    X_test = X_test[usable]

    cal_benign = cal_labels.isin(BENIGN).to_numpy()
    test_benign = test_labels.isin(BENIGN).to_numpy()
    test_attack = ~test_benign

    training_attack_labels = set(
        train_labels[~train_labels.isin(BENIGN)].unique()
    )
    unseen = (
        ~test_labels.isin(BENIGN)
        & ~test_labels.isin(training_attack_labels)
    ).to_numpy()

    for model_name, classifier in algorithms.items():
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            classifier
        )

        model.fit(X_train, y_train)

        cal_scores = model.predict_proba(
            X_cal.loc[cal_benign]
        )[:, 1]
        threshold = choose_threshold(cal_scores)

        scores = model.predict_proba(X_test)[:, 1]
        default_pred = scores >= 0.5
        calibrated_pred = scores >= threshold

        prediction_frames.append(pd.DataFrame({
            "Test file": test_name,
            "Calibration file": calibration_name,
            "Model": model_name,
            "Seed": SEED,
            "Actual label": test_labels.to_numpy(),
            "Attack score": scores,
            "Default prediction": np.where(
                default_pred, "ATTACK", "BENIGN"
            ),
            "Calibrated prediction": np.where(
                calibrated_pred, "ATTACK", "BENIGN"
            ),
            "Calibrated threshold": threshold,
            "Unseen attack label": unseen
        }))

        auc = (
            roc_auc_score(y_test, scores)
            if len(np.unique(y_test)) == 2 else np.nan
        )
        ap = (
            average_precision_score(y_test, scores)
            if len(np.unique(y_test)) == 2 else np.nan
        )

        row = {
            "Test file": test_name,
            "Calibration file": calibration_name,
            "Model": model_name,
            "Seed": SEED,
            "Test records": len(test_data),
            "Threshold": threshold,
            "ROC-AUC": auc,
            "Average precision": ap,
            "Default FPR (%)": 100 * rate(default_pred, test_benign),
            "Calibrated FPR (%)": 100 * rate(calibrated_pred, test_benign),
            "Default attack recall (%)": 100 * rate(default_pred, test_attack),
            "Calibrated attack recall (%)": 100 * rate(calibrated_pred, test_attack),
            "Unseen attack records": int(unseen.sum()),
            "Calibrated unseen recall (%)": 100 * rate(calibrated_pred, unseen)
        }
        rows.append(row)

        print(
            f"{test_name} | {model_name} | "
            f"AUC={auc:.3f} | "
            f"Default recall={row['Default attack recall (%)']:.2f}% | "
            f"Calibrated recall={row['Calibrated attack recall (%)']:.2f}% | "
            f"Test FPR={row['Calibrated FPR (%)']:.2f}%"
        )

result = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUT, index=False)

prediction_path = OUT.with_name(OUT.stem + "_predictions.csv")
pd.concat(prediction_frames, ignore_index=True).to_csv(
    prediction_path, index=False
)
print("Per-flow predictions saved:", prediction_path)

print("\nMODEL COMPARISON SUMMARY")
print(result.round(4).to_string(index=False))
print("\nSaved:", OUT)
print(
    "\nThresholds are calibrated on separate files; the test file is not "
    "used to choose thresholds. Similar flows may still cross file boundaries."
)
