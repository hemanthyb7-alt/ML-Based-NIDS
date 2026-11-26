from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path.home() / "ml-nids"
DATA_DIR = ROOT / "data/raw/MachineLearningCVE"
MODEL_FILE = ROOT / "models/nids_python_candidate.joblib"
RESULTS_DIR = ROOT / "results"

BENIGN = {"BENIGN", "NORMAL"}
CHUNK_SIZE = 50000
SAMPLE_PER_CHUNK = 100
MAX_PER_LABEL_PER_FILE = 1000

TIME_FEATURES = {
    "Flow Duration",
    "Flow IAT Mean", "Flow IAT Std",
    "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean",
    "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean",
    "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
}

if not MODEL_FILE.exists():
    raise SystemExit(
        "Candidate model not found. Run train_python_candidate.py first."
    )

candidate = joblib.load(MODEL_FILE)
features = candidate["feature_columns"]

if candidate.get("time_units") != "seconds":
    raise SystemExit("Unexpected candidate model time units.")

files = sorted(DATA_DIR.rglob("*.csv"))

if len(files) < 2:
    raise SystemExit("At least two CSV files are required.")


def load_sample(file):
    """Sample each label across chunks without loading the entire CSV."""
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
                part = pd.concat(
                    [previous, part], ignore_index=True
                )

            if len(part) > MAX_PER_LABEL_PER_FILE:
                part = part.sample(
                    n=MAX_PER_LABEL_PER_FILE,
                    random_state=42
                )

            selected[label] = part.reset_index(drop=True)

    if not selected:
        raise ValueError(f"No labelled records in {file.name}")

    return pd.concat(selected.values(), ignore_index=True)


print("Loading CSV samples...")
samples = {}

for file in files:
    print("Reading:", file.name)
    samples[file.name] = load_sample(file)

results = []

for test_name in samples:
    print("\nEvaluating held-out file:", test_name)

    test_data = samples[test_name]
    train_data = pd.concat(
        [
            frame for name, frame in samples.items()
            if name != test_name
        ],
        ignore_index=True
    )

    train_labels = train_data["_label_norm"].reset_index(drop=True)
    test_labels = test_data["_label_norm"].reset_index(drop=True)

    y_train = (~train_labels.isin(BENIGN)).astype(int).to_numpy()
    y_test = (~test_labels.isin(BENIGN)).astype(int).to_numpy()

    if len(np.unique(y_train)) < 2:
        print("Skipping fold: training needs benign and attack records.")
        continue

    # Use the candidate model's exact feature order.
    X_train = train_data.reindex(columns=features).apply(
        pd.to_numeric, errors="coerce"
    )
    X_test = test_data.reindex(columns=features).apply(
        pd.to_numeric, errors="coerce"
    )

    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)

    # Keep features that have at least some training values.
    usable = X_train.columns[~X_train.isna().all()]
    X_train = X_train[usable].copy()
    X_test = X_test[usable].copy()

    # Raw CIC-IDS2017 temporal features use microseconds.
    # Convert them to seconds for the Python-aligned candidate.
    for feature in TIME_FEATURES:
        if feature in X_train.columns:
            X_train[feature] /= 1_000_000
            X_test[feature] /= 1_000_000

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    scores = model.predict_proba(X_test)[:, 1]

    benign_mask = test_labels.isin(BENIGN).to_numpy()
    attack_mask = ~benign_mask

    known_training_labels = set(train_labels.unique())
    unseen_mask = (
        ~test_labels.isin(BENIGN)
        & ~test_labels.isin(known_training_labels)
    ).to_numpy()

    def rate(values, mask):
        return (
            float(np.mean(values[mask]))
            if np.any(mask) else float("nan")
        )

    tp = int(np.sum((predictions == 1) & (y_test == 1)))
    fp = int(np.sum((predictions == 1) & (y_test == 0)))

    precision = tp / (tp + fp) if tp + fp else 0.0
    fpr = rate(predictions == 1, benign_mask)
    recall = rate(predictions == 1, attack_mask)

    if len(np.unique(y_test)) == 2:
        auc = roc_auc_score(y_test, scores)
        ap = average_precision_score(y_test, scores)
    else:
        auc, ap = float("nan"), float("nan")

    row = {
        "Test file": test_name,
        "Test records": len(test_data),
        "Features used": len(usable),
        "False-positive rate (%)": 100 * fpr,
        "Attack recall (%)": 100 * recall,
        "Attack precision (%)": 100 * precision,
        "ROC-AUC": auc,
        "Average precision": ap,
        "Unseen attack records": int(unseen_mask.sum()),
        "Unseen attack recall (%)": 100 * rate(
            predictions == 1, unseen_mask
        ),
    }

    results.append(row)

    print(f"Test records: {row['Test records']}")
    print(f"False-positive rate: {row['False-positive rate (%)']:.2f}%")
    print(f"Attack recall: {row['Attack recall (%)']:.2f}%")
    print(f"Attack precision: {row['Attack precision (%)']:.2f}%")
    print(f"ROC-AUC: {row['ROC-AUC']:.4f}")
    print(f"Average precision: {row['Average precision']:.4f}")

    if unseen_mask.any():
        print(
            "Unseen-label detection rate:",
            f"{row['Unseen attack recall (%)']:.2f}%"
        )
    else:
        print("No unseen attack labels in this fold.")


if not results:
    raise SystemExit("No valid evaluations completed.")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

output = RESULTS_DIR / "python_candidate_cross_file.csv"
summary = pd.DataFrame(results)
summary.to_csv(output, index=False)

print("\nFINAL PYTHON CANDIDATE RESULTS")
print(summary.round(4).to_string(index=False))
print("\nSaved:", output)

print(
    "\nThis is a cross-file benchmark evaluation, not proof of live-network "
    "accuracy. Similar or duplicate flows may exist across capture files."
)
