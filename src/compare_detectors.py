from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.home() / "ml-nids"
INPUT = ROOT / "results/leave_one_file_out_predictions.csv"
OUT = ROOT / "results"

if not INPUT.exists():
    raise SystemExit(f"Prediction file not found: {INPUT}")

df = pd.read_csv(INPUT)

required = {
    "Test file", "Actual label", "RF prediction",
    "Anomaly score", "Anomaly threshold"
}

missing = required - set(df.columns)
if missing:
    raise SystemExit(f"Missing columns: {sorted(missing)}")

df["Label"] = df["Actual label"].astype(str).str.strip().str.upper()
df["Anomaly score"] = pd.to_numeric(
    df["Anomaly score"], errors="coerce"
)
df["Anomaly threshold"] = pd.to_numeric(
    df["Anomaly threshold"], errors="coerce"
)

benign = df["Label"].isin({"BENIGN", "NORMAL"}).to_numpy()
attack = ~benign

rf = (
    df["RF prediction"].astype(str).str.upper()
    == "ATTACK"
).to_numpy()

# Use the same calibrated anomaly threshold from each held-out fold.
if_flag = (
    df["Anomaly score"] < df["Anomaly threshold"]
).fillna(False).to_numpy()

combined = rf | if_flag

df["RF flagged"] = rf
df["IF flagged"] = if_flag
df["Combined flagged"] = combined

def rate(values, mask):
    return float(np.mean(values[mask])) if mask.any() else np.nan

rows = []

for filename, group in df.groupby("Test file", sort=True):
    idx = group.index.to_numpy()

    b = benign[idx]
    a = attack[idx]

    rf_g = rf[idx]
    if_g = if_flag[idx]
    combined_g = combined[idx]

    missed_by_rf = a & ~rf_g
    additional_benign = b & ~rf_g

    rows.append({
        "Test file": filename,
        "Records": len(group),
        "RF false-positive rate (%)": 100 * rate(rf_g, b),
        "IF false-positive rate (%)": 100 * rate(if_g, b),
        "Combined false-positive rate (%)": 100 * rate(combined_g, b),
        "RF attack recall (%)": 100 * rate(rf_g, a),
        "IF attack recall (%)": 100 * rate(if_g, a),
        "Combined attack recall (%)": 100 * rate(combined_g, a),
        "Extra attack catch among RF misses (%)": (
            100 * rate(if_g, missed_by_rf)
        ),
        "Extra benign alerts among RF accepted (%)": (
            100 * rate(if_g, additional_benign)
        )
    })

summary = pd.DataFrame(rows)

print("\nDETECTOR COMPARISON BY TEST FILE")
print("=" * 100)
print(summary.round(2).to_string(index=False))

output = OUT / "detector_comparison.csv"
summary.to_csv(output, index=False)

# Also show results for each traffic label.
label_rows = []

for (filename, label), group in df.groupby(
    ["Test file", "Label"], sort=True
):
    idx = group.index.to_numpy()
    mask = np.ones(len(group), dtype=bool)

    label_rows.append({
        "Test file": filename,
        "Label": label,
        "Records": len(group),
        "RF flagged (%)": 100 * rate(rf[idx], mask),
        "IF flagged (%)": 100 * rate(if_flag[idx], mask),
        "Combined flagged (%)": 100 * rate(combined[idx], mask)
    })

label_summary = pd.DataFrame(label_rows)
label_output = OUT / "detector_comparison_by_label.csv"
label_summary.to_csv(label_output, index=False)

print("\nWEDNESDAY RESULTS BY LABEL")
print("=" * 80)

wednesday = label_summary[
    label_summary["Test file"].str.lower().str.contains("wednesday")
]

if not wednesday.empty:
    print(wednesday.round(2).to_string(index=False))
else:
    print("No Wednesday rows found in the prediction file.")

print("\nSaved:", output)
print("Saved:", label_output)
