from pathlib import Path
import sys
import joblib
import pandas as pd
import numpy as np

ROOT = Path.home() / "ml-nids"
MODEL_PATH = ROOT / "models/baseline_nids.joblib"
DATA_DIR = ROOT / "data/raw/MachineLearningCVE"

if not MODEL_PATH.exists():
    sys.exit("Model not found. Run train_baseline.py first.")

files = sorted(DATA_DIR.rglob("*.csv"))

if not files:
    sys.exit("No dataset CSV files found.")

# Load the trained model and feature list.
saved = joblib.load(MODEL_PATH)
model = saved["model"]
features = saved["feature_columns"]

# Read a small sample from the first CSV.
file = files[0]
df = pd.read_csv(file, nrows=100, low_memory=False)
df.columns = [
    str(c).strip().lstrip("\ufeff") for c in df.columns
]

print("Dataset:", file.name)

label_col = next(
    (c for c in df.columns if c.lower() == "label"),
    None
)

# Ensure test data uses the exact feature order from training.
X = df.reindex(columns=features)

for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors="coerce")

X = X.replace([np.inf, -np.inf], np.nan)

predictions = model.predict(X)
probabilities = model.predict_proba(X)[:, 1]

results = pd.DataFrame({
    "Prediction": [
        "ATTACK" if p == 1 else "BENIGN"
        for p in predictions
    ],
    "Attack probability": probabilities.round(3)
})

if label_col:
    results.insert(0, "Actual label", df[label_col].astype(str))

print("\nFirst 10 predictions:")
print(results.head(10).to_string(index=False))

output = ROOT / "results/predictions.csv"
output.parent.mkdir(parents=True, exist_ok=True)
results.to_csv(output, index=False)

print("\nPredictions saved to:", output)
