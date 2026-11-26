from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path.home() / "ml-nids"
FILE = ROOT / "results/leave_one_file_out_predictions.csv"

if not FILE.exists():
    raise SystemExit("Run leave_one_file_out.py first.")

df = pd.read_csv(FILE)
df["Actual label"] = (
    df["Actual label"].astype(str).str.strip().str.upper()
)

required = {
    "Test file", "Actual label",
    "RF attack probability", "Anomaly score"
}
if not required.issubset(df.columns):
    raise SystemExit("Required score columns are missing.")

benign_names = {"BENIGN", "NORMAL"}
rows = []

for filename, group in df.groupby("Test file", sort=True):
    labels = group["Actual label"]
    y = (~labels.isin(benign_names)).astype(int).to_numpy()

    rf_score = pd.to_numeric(
        group["RF attack probability"], errors="coerce"
    ).to_numpy()

    # Lower Isolation Forest scores mean more anomalous,
    # so negate them to make higher scores indicate attacks.
    anomaly_score = -pd.to_numeric(
        group["Anomaly score"], errors="coerce"
    ).to_numpy()

    for model_name, score in [
        ("Random Forest", rf_score),
        ("Isolation Forest", anomaly_score)
    ]:
        valid = np.isfinite(score)
        y_valid = y[valid]
        score_valid = score[valid]

        if len(np.unique(y_valid)) < 2:
            auc, ap = np.nan, np.nan
        else:
            auc = roc_auc_score(y_valid, score_valid)
            ap = average_precision_score(y_valid, score_valid)

        rows.append({
            "Test file": filename,
            "Model": model_name,
            "Records": int(valid.sum()),
            "Attack prevalence (%)": 100 * y_valid.mean(),
            "ROC-AUC": auc,
            "Average precision": ap
        })

results = pd.DataFrame(rows)
output = ROOT / "results/ranking_metrics.csv"
results.to_csv(output, index=False)

print("\nTHRESHOLD-INDEPENDENT RANKING METRICS")
print(results.round(4).to_string(index=False))
print("\nSaved:", output)
