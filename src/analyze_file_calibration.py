from pathlib import Path
import pandas as pd

ROOT = Path.home() / "ml-nids"
INPUT = ROOT / "results/file_calibration_predictions.csv"
OUTPUT = ROOT / "results/file_calibration_by_attack.csv"

if not INPUT.exists():
    raise SystemExit("Run evaluate_file_calibration.py first.")

df = pd.read_csv(INPUT)

benign_labels = {"BENIGN", "NORMAL"}
df["Actual label"] = (
    df["Actual label"].astype(str).str.strip().str.upper()
)

df["Default flagged"] = (
    df["Default prediction"].astype(str).str.upper() == "ATTACK"
)
df["Calibrated flagged"] = (
    df["Calibrated prediction"].astype(str).str.upper() == "ATTACK"
)

df["Traffic type"] = df["Actual label"].apply(
    lambda x: "Benign" if x in benign_labels else "Attack"
)

rows = []

for (filename, label), group in df.groupby(
    ["Test file", "Actual label"], sort=True
):
    is_benign = label in benign_labels

    rows.append({
        "Test file": filename,
        "Actual label": label,
        "Traffic type": "Benign" if is_benign else "Attack",
        "Unseen attack label": (
            bool(group["Unseen attack label"].astype(str)
                 .str.lower().isin({"true", "1"}).any())
            if not is_benign else False
        ),
        "Records": len(group),
        "Default flagged (%)": 100 * group["Default flagged"].mean(),
        "Calibrated flagged (%)": 100 * group["Calibrated flagged"].mean()
    })

result = pd.DataFrame(rows)
result.to_csv(OUTPUT, index=False)

print("\nATTACK-FAMILY RESULTS")
print("=" * 90)

attacks = result[result["Traffic type"] == "Attack"]

if attacks.empty:
    print("No attack records found.")
else:
    print(
        attacks.sort_values(
            ["Test file", "Default flagged (%)"]
        ).round(2).to_string(index=False)
    )

print("\nBENIGN FALSE-ALERT RESULTS")
print("=" * 90)

benign = result[result["Traffic type"] == "Benign"]

if benign.empty:
    print("No benign records found.")
else:
    print(benign.round(2).to_string(index=False))

print("\nSaved full report:", OUTPUT)
