from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.home() / "ml-nids"
DATA_DIR = ROOT / "data/raw/MachineLearningCVE"
PRED_FILE = ROOT / "results/leave_one_file_out_predictions.csv"
OUTPUT = ROOT / "results/unseen_threshold_results.csv"

BENIGN = {"BENIGN", "NORMAL"}

if not PRED_FILE.exists():
    raise SystemExit("Run leave_one_file_out.py first.")

predictions = pd.read_csv(PRED_FILE)

required = {
    "Test file", "Actual label",
    "RF default prediction", "RF prediction",
    "Combined decision"
}

missing = required - set(predictions.columns)
if missing:
    raise SystemExit(f"Missing prediction columns: {sorted(missing)}")


def norm(values):
    return values.astype(str).str.strip().str.upper()


# Find which attack labels are present in each original CSV.
files = sorted(DATA_DIR.rglob("*.csv"))
labels_by_file = {}

for file in files:
    header = pd.read_csv(file, nrows=0, low_memory=False)

    label_col = next(
        (
            c for c in header.columns
            if str(c).strip().lstrip("\ufeff").lower() == "label"
        ),
        None
    )

    if label_col is None:
        continue

    found = set()

    for chunk in pd.read_csv(
        file,
        usecols=[label_col],
        chunksize=100000,
        low_memory=False
    ):
        found.update(norm(chunk[label_col]).unique())

    labels_by_file[file.name] = found


rows = []

for filename, group in predictions.groupby("Test file", sort=True):
    if filename not in labels_by_file:
        print("Skipping unmatched file:", filename)
        continue

    training_labels = set()

    for other_file, other_labels in labels_by_file.items():
        if other_file != filename:
            training_labels.update(other_labels)

    labels = norm(group["Actual label"]).reset_index(drop=True)

    benign = labels.isin(BENIGN).to_numpy()
    unseen = (
        ~labels.isin(BENIGN)
        & ~labels.isin(training_labels)
    ).to_numpy()

    # Evaluate only benign and unseen-attack records.
    evaluate = benign | unseen

    if not unseen.any():
        print(f"\n{filename}: no unseen attack labels.")
        continue

    methods = {
        "Random Forest default": (
            group["RF default prediction"].astype(str)
            .str.upper().eq("ATTACK").to_numpy()
        ),
        "Random Forest calibrated": (
            group["RF prediction"].astype(str)
            .str.upper().eq("ATTACK").to_numpy()
        ),
        "Combined detector": (
            group["Combined decision"].astype(str)
            .str.upper().eq("SUSPICIOUS").to_numpy()
        )
    }

    def rate(values, mask):
        return float(values[mask].mean()) if mask.any() else np.nan

    print(f"\n{filename}")
    print("Unseen attack labels:", sorted(set(labels[unseen])))
    print("Unseen attack records:", int(unseen.sum()))
    print("Benign records:", int(benign.sum()))

    for method, flags in methods.items():
        # Restrict precision to benign + unseen attacks only.
        selected_flags = flags[evaluate]
        selected_truth = unseen[evaluate]

        tp = int(np.sum(selected_flags & selected_truth))
        fp = int(np.sum(selected_flags & ~selected_truth))

        precision = tp / (tp + fp) if (tp + fp) else 0.0

        result = {
            "Test file": filename,
            "Model": method,
            "Unseen attack labels": ", ".join(sorted(set(labels[unseen]))),
            "Unseen attack records": int(unseen.sum()),
            "Benign records": int(benign.sum()),
            "False-positive rate (%)": 100 * rate(flags, benign),
            "Unseen attack recall (%)": 100 * rate(flags, unseen),
            "Precision on evaluated records (%)": 100 * precision
        }

        rows.append(result)

        print(
            f"  {method}: "
            f"FPR={result['False-positive rate (%)']:.2f}%, "
            f"unseen recall={result['Unseen attack recall (%)']:.2f}%, "
            f"precision={result['Precision on evaluated records (%)']:.2f}%"
        )


if not rows:
    raise SystemExit("No valid unseen-attack comparisons were produced.")

result_df = pd.DataFrame(rows)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
result_df.to_csv(OUTPUT, index=False)

print("\nUNSEEN-ATTACK THRESHOLD RESULTS")
print(result_df.round(2).to_string(index=False))
print("\nSaved:", OUTPUT)
