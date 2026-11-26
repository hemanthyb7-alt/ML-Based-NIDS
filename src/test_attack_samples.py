from pathlib import Path
import joblib
import pandas as pd
import numpy as np

ROOT = Path.home() / "ml-nids"
DATA_DIR = ROOT / "data/raw/MachineLearningCVE"
MODEL_PATH = ROOT / "models/baseline_nids.joblib"

if not MODEL_PATH.exists():
    raise SystemExit("Train the baseline model first.")

saved = joblib.load(MODEL_PATH)
model = saved["model"]
features = saved["feature_columns"]

samples = []
counts = {}
MAX_PER_LABEL = 5

for file in sorted(DATA_DIR.rglob("*.csv")):
    header = pd.read_csv(file, nrows=0, low_memory=False)
    header.columns = [
        str(c).strip().lstrip("\ufeff") for c in header.columns
    ]

    label_col = next(
        (c for c in header.columns if c.lower() == "label"),
        None
    )

    if label_col is None:
        continue

    print("Searching:", file.name)

    for chunk in pd.read_csv(
        file, chunksize=50000, low_memory=False
    ):
        chunk.columns = [
            str(c).strip().lstrip("\ufeff") for c in chunk.columns
        ]

        labels = chunk[label_col].astype(str).str.strip()

        for label in labels.unique():
            if counts.get(label, 0) >= MAX_PER_LABEL:
                continue

            remaining = MAX_PER_LABEL - counts.get(label, 0)

            rows = chunk.loc[labels == label].head(remaining)

            if not rows.empty:
                samples.append(rows.copy())
                counts[label] = counts.get(label, 0) + len(rows)

data = pd.concat(samples, ignore_index=True) if samples else pd.DataFrame()

if data.empty:
    raise SystemExit("No labelled records found.")

X = data.reindex(columns=features).copy()

for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors="coerce")

X = X.replace([np.inf, -np.inf], np.nan)

predictions = model.predict(X)
attack_prob = model.predict_proba(X)[:, 1]

results = pd.DataFrame({
    "Actual label": data[
        next(c for c in data.columns if c.lower() == "label")
    ].astype(str).str.strip().values,
    "Predicted": [
        "ATTACK" if p == 1 else "BENIGN" for p in predictions
    ],
    "Attack probability": attack_prob.round(3)
})

print("\nNumber of examples found for each class:")
print(results["Actual label"].value_counts().to_string())

print("\nPredictions:")
print(results.to_string(index=False))

output = ROOT / "results/attack_sample_predictions.csv"
output.parent.mkdir(parents=True, exist_ok=True)
results.to_csv(output, index=False)

print("\nResults saved to:", output)
