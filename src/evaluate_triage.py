from pathlib import Path
import pandas as pd

ROOT = Path.home() / "ml-nids"
INPUT = ROOT / "results/nids_triage_results.csv"
OUTPUT = ROOT / "results/final_triage_metrics.csv"

if not INPUT.exists():
    raise SystemExit(
        f"Results file not found: {INPUT}. "
        "Run create_triage_report.py first."
    )

df = pd.read_csv(INPUT)

required = {"Test file", "Actual label", "NIDS decision"}
missing = required - set(df.columns)

if missing:
    raise SystemExit(f"Missing columns: {sorted(missing)}")

labels = df["Actual label"].astype(str).str.strip().str.upper()
benign = labels.isin({"BENIGN", "NORMAL"})

decision = df["NIDS decision"].astype(str).str.upper()
attack_alert = decision.eq("ATTACK ALERT")
review = decision.eq("REVIEW")
flagged = attack_alert | review

def pct(numerator, denominator):
    return 100 * numerator / denominator if denominator else float("nan")

def calculate(group):
    actual = group["Actual label"].astype(str).str.strip().str.upper()
    is_benign = actual.isin({"BENIGN", "NORMAL"})
    is_attack = ~is_benign

    d = group["NIDS decision"].astype(str).str.upper()
    alert = d.eq("ATTACK ALERT")
    review = d.eq("REVIEW")
    flagged = alert | review

    attack_alert_precision = (
        100 * (alert & is_attack).sum() / alert.sum()
        if alert.sum() else float("nan")
    )

    return {
        "Records": len(group),
        "Benign records": int(is_benign.sum()),
        "Attack records": int(is_attack.sum()),
        "Benign attack-alert rate (%)": pct(
            (alert & is_benign).sum(), is_benign.sum()
        ),
        "Benign review rate (%)": pct(
            (review & is_benign).sum(), is_benign.sum()
        ),
        "Benign total flagged (%)": pct(
            (flagged & is_benign).sum(), is_benign.sum()
        ),
        "Attack-alert recall (%)": pct(
            (alert & is_attack).sum(), is_attack.sum()
        ),
        "Attack flagged recall (%)": pct(
            (flagged & is_attack).sum(), is_attack.sum()
        ),
        "Attack-alert precision (%)": attack_alert_precision
    }

rows = []

rows.append({
    "Test file": "ALL FILES",
    **calculate(df)
})

for filename, group in df.groupby("Test file", sort=True):
    rows.append({
        "Test file": filename,
        **calculate(group)
    })

result = pd.DataFrame(rows)
result.to_csv(OUTPUT, index=False)

print("\nFINAL NIDS EVALUATION")
print("=" * 100)
print(result.round(2).to_string(index=False))
print("\nSaved:", OUTPUT)
