from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path.home() / "ml-nids"
DATA_DIR = ROOT / "data/raw/MachineLearningCVE"
PRED_FILE = ROOT / "results/leave_one_file_out_predictions.csv"
OUT_FILE = ROOT / "results/unseen_attack_metrics.csv"

BENIGN = {"BENIGN", "NORMAL"}

if not PRED_FILE.exists():
    raise SystemExit("Prediction CSV not found. Run leave_one_file_out.py first.")

pred = pd.read_csv(PRED_FILE)

required = {
    "Test file", "Actual label",
    "RF attack probability", "Anomaly score"
}
missing = required - set(pred.columns)

if missing:
    raise SystemExit(f"Missing prediction columns: {sorted(missing)}")

def normalise(values):
    return values.astype(str).str.strip().str.upper()

# Read only the label column from each original CSV.
# This determines which labels occur in each capture file.
files = sorted(DATA_DIR.rglob("*.csv"))
labels_by_file = {}

for file in files:
    header = pd.read_csv(file, nrows=0, low_memory=False)
    label_col = next(
        (c for c in header.columns
         if str(c).strip().lstrip("\ufeff").lower() == "label"),
        None
    )

    if label_col is None:
        continue

    found = set()

    for chunk in pd.read_csv(
        file, usecols=[label_col],
        chunksize=100000, low_memory=False
    ):
        found.update(normalise(chunk[label_col]).unique())

    labels_by_file[file.name] = found

rows = []

for test_file, group in pred.groupby("Test file", sort=True):
    if test_file not in labels_by_file:
        print("Skipping unmatched file:", test_file)
        continue

    # The training files are all files other than this fold's test file.
    training_labels = set()

    for filename, file_labels in labels_by_file.items():
        if filename != test_file:
            training_labels.update(file_labels)

    labels = normalise(group["Actual label"]).reset_index(drop=True)
    benign = labels.isin(BENIGN).to_numpy()
    unseen = (~labels.isin(BENIGN) & ~labels.isin(training_labels)).to_numpy()

    # Compare only benign rows and previously unseen attack labels.
    evaluate = benign | unseen
    y = unseen[evaluate].astype(int)

    unseen_names = sorted(set(labels[unseen]))

    print(f"\n{test_file}")
    print("Unseen attack labels:", unseen_names or "None")
    print("Unseen attack records:", int(unseen.sum()))
    print("Benign comparison records:", int(benign.sum()))

    if not unseen.any():
        print("No unseen attack labels in this file; skipping metrics.")
        continue

    if not benign.any():
        print("No benign comparison records; skipping metrics.")
        continue

    model_scores = {
        "Random Forest": pd.to_numeric(
            group["RF attack probability"], errors="coerce"
        ).to_numpy(),
        "Isolation Forest": -pd.to_numeric(
            group["Anomaly score"], errors="coerce"
        ).to_numpy()
    }

    for model_name, scores in model_scores.items():
        scores = scores[evaluate]
        valid = np.isfinite(scores)
        y_valid = y[valid]
        score_valid = scores[valid]

        if len(np.unique(y_valid)) < 2:
            auc, ap = np.nan, np.nan
        else:
            auc = roc_auc_score(y_valid, score_valid)
            ap = average_precision_score(y_valid, score_valid)

        rows.append({
            "Test file": test_file,
            "Model": model_name,
            "Unseen attack labels": ", ".join(unseen_names),
            "Unseen attack records": int(unseen.sum()),
            "Benign records": int(benign.sum()),
            "Attack prevalence (%)": 100 * float(y.mean()),
            "ROC-AUC": auc,
            "Average precision": ap
        })

if not rows:
    raise SystemExit("No valid unseen-attack evaluation was produced.")

result = pd.DataFrame(rows)
result.to_csv(OUT_FILE, index=False)

print("\nUNSEEN-ATTACK RANKING RESULTS")
print(result.round(4).to_string(index=False))
print("\nSaved:", OUT_FILE)
