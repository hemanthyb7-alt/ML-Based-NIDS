from pathlib import Path
import pandas as pd

ROOT = Path.home() / "ml-nids"
INPUT = ROOT / "results/leave_one_file_out_predictions.csv"
OUTPUT = ROOT / "results/per_attack_failures.csv"

if not INPUT.exists():
    raise SystemExit(f"Prediction file not found: {INPUT}")

df = pd.read_csv(INPUT)

required = {
    "Test file", "Actual label",
    "RF prediction", "Combined decision"
}

if not required.issubset(df.columns):
    raise SystemExit("Required columns are missing from the CSV.")

df["Actual label"] = (
    df["Actual label"].astype(str).str.strip().str.upper()
)

df["RF flagged"] = (
    df["RF prediction"].astype(str).str.upper() == "ATTACK"
)

df["Combined flagged"] = (
    df["Combined decision"].astype(str).str.upper()
    == "SUSPICIOUS"
)

benign_labels = {"BENIGN", "NORMAL"}
results = []

for test_file, file_group in df.groupby("Test file"):
    # The held-out file's labels are compared with labels
    # appearing in the other capture files.
    labels_in_training_files = set(
        df.loc[df["Test file"] != test_file, "Actual label"]
    )

    for label, group in file_group.groupby("Actual label"):
        is_benign = label in benign_labels

        results.append({
            "Test file": test_file,
            "Actual label": label,
            "Traffic type": "Benign" if is_benign else "Attack",
            "Training status": (
                "Benign"
                if is_benign
                else (
                    "Seen label"
                    if label in labels_in_training_files
                    else "Unseen label"
                )
            ),
            "Records": len(group),
            "RF detection %": 100 * group["RF flagged"].mean(),
            "Combined detection %": (
                100 * group["Combined flagged"].mean()
            )
        })

report = pd.DataFrame(results)

report = report.sort_values(
    ["Test file", "Traffic type", "RF detection %", "Records"],
    ascending=[True, True, True, False]
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
report.to_csv(OUTPUT, index=False)

print("\nPER-ATTACK RESULTS")
print("=" * 90)

for test_file, group in report.groupby("Test file", sort=True):
    print(f"\nCapture file: {test_file}")
    print(
        group[
            [
                "Actual label",
                "Training status",
                "Records",
                "RF detection %",
                "Combined detection %"
            ]
        ].to_string(
            index=False,
            formatters={
                "RF detection %": lambda x: f"{x:.2f}%",
                "Combined detection %": lambda x: f"{x:.2f}%"
            }
        )
    )

print("\nSaved full report:", OUTPUT)
