from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.home() / "ml-nids"
INPUT = ROOT / "results/leave_one_file_out_predictions.csv"
OUTPUT = ROOT / "results/nids_triage_results.csv"

if not INPUT.exists():
    raise SystemExit(
        "Prediction file not found. Run leave_one_file_out.py first."
    )

df = pd.read_csv(INPUT)

required = {
    "Test file", "Actual label", "RF prediction",
    "Anomaly score", "Anomaly threshold"
}

missing = required - set(df.columns)
if missing:
    raise SystemExit(f"Missing columns: {sorted(missing)}")

df["Actual label"] = (
    df["Actual label"].astype(str).str.strip().str.upper()
)

rf_attack = (
    df["RF prediction"].astype(str).str.upper() == "ATTACK"
)

score = pd.to_numeric(df["Anomaly score"], errors="coerce")
threshold = pd.to_numeric(df["Anomaly threshold"], errors="coerce")

anomaly_flag = (score < threshold).fillna(False)

# Three-level alert policy.
df["NIDS decision"] = np.select(
    [
        rf_attack,
        (~rf_attack) & anomaly_flag
    ],
    [
        "ATTACK ALERT",
        "REVIEW"
    ],
    default="LIKELY BENIGN"
)

# Summarise each capture file.
print("\nNIDS ALERT SUMMARY")
print("=" * 65)

for filename, group in df.groupby("Test file", sort=True):
    print(f"\n{filename}")
    print(group["NIDS decision"].value_counts().to_string())

# Measure benign traffic alerts separately.
benign = df["Actual label"].isin({"BENIGN", "NORMAL"})

print("\nBENIGN TRAFFIC ASSESSMENT")
print("=" * 65)

if benign.any():
    benign_decisions = df.loc[benign, "NIDS decision"]
    total = len(benign_decisions)

    for decision in ["ATTACK ALERT", "REVIEW", "LIKELY BENIGN"]:
        count = int((benign_decisions == decision).sum())
        print(
            f"{decision}: {count}/{total} "
            f"({100 * count / total:.2f}%)"
        )

# Save per-flow triage decisions.
df.to_csv(OUTPUT, index=False)

print("\nSaved detailed decisions to:")
print(OUTPUT)
