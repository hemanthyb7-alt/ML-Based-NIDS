from pathlib import Path
import argparse
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path.home() / "ml-nids"
MODEL_PATH = ROOT / "models/baseline_nids.joblib"
RESULTS_DIR = ROOT / "results"

parser = argparse.ArgumentParser(
    description="Classify network-flow CSV records using the NIDS baseline."
)
parser.add_argument(
    "csv_file",
    help="Path to a network-flow CSV file"
)
args = parser.parse_args()

input_path = Path(args.csv_file).expanduser()

if not MODEL_PATH.exists():
    sys.exit(
        f"Model not found: {MODEL_PATH}\n"
        "Train the baseline model first."
    )

if not input_path.is_file():
    sys.exit(f"Input CSV not found: {input_path}")

# Load the previously trained baseline model.
saved = joblib.load(MODEL_PATH)
model = saved["model"]
feature_columns = saved["feature_columns"]

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

output_path = RESULTS_DIR / f"{input_path.stem}_predictions.csv"

print("Model:", MODEL_PATH.name)
print("Input:", input_path.name)
print("Features expected:", len(feature_columns))

# Process the file in chunks to reduce memory use.
first_chunk = True
total_rows = 0
attack_count = 0
benign_count = 0

identifier_names = [
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Protocol",
    "Timestamp"
]

try:
    for chunk in pd.read_csv(
        input_path,
        chunksize=50000,
        low_memory=False
    ):
        # Normalise column names without changing feature meanings.
        chunk.columns = [
            str(c).strip().lstrip("\ufeff")
            for c in chunk.columns
        ]

        # Never use the answer label as a model input.
        label_column = next(
            (c for c in chunk.columns if c.lower() == "label"),
            None
        )

        # Check that the CSV has the expected feature schema.
        missing = [
            c for c in feature_columns
            if c not in chunk.columns
        ]

        if missing:
            preview = ", ".join(missing[:10])
            sys.exit(
                "Input CSV is missing required model features.\n"
                f"Examples: {preview}\n"
                "Use a compatible flow-export format."
            )

        # Preserve useful information for reviewing alerts.
        result = pd.DataFrame(index=chunk.index)

        for col in identifier_names:
            if col in chunk.columns:
                result[col] = chunk[col]

        if label_column:
            result["Actual label"] = chunk[label_column].astype(str)

        # Select features in exactly the training order.
        X = chunk[feature_columns].apply(
            pd.to_numeric, errors="coerce"
        )
        X = X.replace([np.inf, -np.inf], np.nan)

        # Predict normal versus attack.
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)[:, 1]

        result["Prediction"] = np.where(
            predictions == 1, "ATTACK", "BENIGN"
        )
        result["Attack probability"] = probabilities.round(5)

        result.to_csv(
            output_path,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        first_chunk = False
        total_rows += len(result)
        attack_count += int(np.sum(predictions == 1))
        benign_count += int(np.sum(predictions == 0))

except pd.errors.EmptyDataError:
    sys.exit("The input CSV is empty.")

if total_rows == 0:
    sys.exit("No records were processed.")

print("\nPrediction complete.")
print("Total flows:", total_rows)
print("Predicted attacks:", attack_count)
print("Predicted benign:", benign_count)
print("Attack alert rate: {:.2f}%".format(
    100 * attack_count / total_rows
))
print("Output saved to:", output_path)
