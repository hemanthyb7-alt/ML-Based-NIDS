from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.home() / "ml-nids"
RESULTS = ROOT / "results"

drift_file = RESULTS / "benign_traffic_drift.csv"
prediction_file = RESULTS / "cross_file_predictions.csv"

if not drift_file.exists():
    raise SystemExit(f"Missing file: {drift_file}")

if not prediction_file.exists():
    raise SystemExit(f"Missing file: {prediction_file}")

report_lines = []

def report(text=""):
    print(text)
    report_lines.append(str(text))

# ---------------------------------------
# 1. Summarise feature distribution shifts
# ---------------------------------------
drift = pd.read_csv(drift_file)
drift["PSI"] = pd.to_numeric(drift["PSI"], errors="coerce")
valid_psi = drift.dropna(subset=["PSI"]).sort_values(
    "PSI", ascending=False
)

report("=" * 55)
report("NIDS RESEARCH SUMMARY")
report("=" * 55)

report("\n1. BENIGN TRAFFIC DRIFT")
report(f"Features analysed: {len(valid_psi)}")

if not valid_psi.empty:
    report(f"Maximum PSI: {valid_psi['PSI'].max():.4f}")
    report(f"Median PSI: {valid_psi['PSI'].median():.4f}")
    report(
        "Features with PSI >= 0.10: "
        f"{(valid_psi['PSI'] >= 0.10).sum()}"
    )
    report(
        "Features with PSI >= 0.25: "
        f"{(valid_psi['PSI'] >= 0.25).sum()}"
    )

    report("\nTop 10 features by PSI:")
    report(
        valid_psi[["Feature", "PSI"]]
        .head(10)
        .round(4)
        .to_string(index=False)
    )

# ---------------------------------------
# 2. Summarise Wednesday test predictions
# ---------------------------------------
pred = pd.read_csv(prediction_file)

required = {
    "Actual label", "RF prediction", "Combined decision"
}
missing = required - set(pred.columns)

if missing:
    raise SystemExit(f"Missing prediction columns: {missing}")

labels = pred["Actual label"].astype(str).str.strip().str.upper()
benign = labels.isin({"BENIGN", "NORMAL"}).to_numpy()
attack = ~benign

rf_flag = (
    pred["RF prediction"].astype(str).str.upper()
    == "ATTACK"
).to_numpy()

combined_flag = (
    pred["Combined decision"].astype(str).str.upper()
    == "SUSPICIOUS"
).to_numpy()

def rate(mask, values):
    return float(values[mask].mean()) if mask.any() else float("nan")

report("\n2. CROSS-FILE TEST")
report(f"Test records: {len(pred)}")
report(f"Benign records: {benign.sum()}")
report(f"Attack records: {attack.sum()}")

report(
    "Random Forest benign false-positive rate: "
    f"{rate(benign, rf_flag):.2%}"
)
report(
    "Combined benign false-positive rate: "
    f"{rate(benign, combined_flag):.2%}"
)
report(
    "Random Forest attack detection rate: "
    f"{rate(attack, rf_flag):.2%}"
)
report(
    "Combined attack detection rate: "
    f"{rate(attack, combined_flag):.2%}"
)

# ---------------------------------------
# 3. Results by traffic label
# ---------------------------------------
report("\n3. DETECTION RATE BY LABEL")
report(
    f"{'Label':30s} {'Rows':>7s} "
    f"{'RF flagged':>12s} {'Combined flagged':>17s}"
)

per_label = []

for label in sorted(labels.unique()):
    mask = (labels.to_numpy() == label)
    row = {
        "Label": label,
        "Records": int(mask.sum()),
        "RF detection rate": rate(mask, rf_flag),
        "Combined detection rate": rate(mask, combined_flag)
    }
    per_label.append(row)

    report(
        f"{label:30s} {row['Records']:7d} "
        f"{row['RF detection rate']:11.2%} "
        f"{row['Combined detection rate']:16.2%}"
    )

# ---------------------------------------
# 4. Save reproducible outputs
# ---------------------------------------
RESULTS.mkdir(parents=True, exist_ok=True)

(RESULTS / "research_summary.txt").write_text(
    "\n".join(report_lines) + "\n"
)

pd.DataFrame(per_label).to_csv(
    RESULTS / "per_label_summary.csv", index=False
)

report("\nSaved:")
report(str(RESULTS / "research_summary.txt"))
report(str(RESULTS / "per_label_summary.csv"))
