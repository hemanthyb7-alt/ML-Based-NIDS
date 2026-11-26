from pathlib import Path
import pandas as pd

ROOT = Path.home() / "ml-nids"
RESULTS = ROOT / "results"
SEEDS = [42, 123, 2026]
BENIGN = {"BENIGN", "NORMAL"}

frames = []

for seed in SEEDS:
    path = RESULTS / f"model_comparison_seed_{seed}_predictions.csv"

    if not path.exists():
        print(f"MISSING: {path.name}")
        continue

    df = pd.read_csv(path, low_memory=False)
    df["Seed"] = seed

    required = {
        "Test file", "Model", "Actual label",
        "Default prediction", "Calibrated prediction"
    }
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"{path.name} missing columns: {sorted(missing)}")

    df["Actual label"] = (
        df["Actual label"].astype(str).str.strip().str.upper()
    )
    df["Default prediction"] = (
        df["Default prediction"].astype(str).str.strip().str.upper()
    )
    df["Calibrated prediction"] = (
        df["Calibrated prediction"].astype(str).str.strip().str.upper()
    )

    df = df[~df["Actual label"].isin(BENIGN | {"", "NAN", "NONE"})].copy()

    if "Unseen attack label" in df.columns:
        df["Unseen"] = (
            df["Unseen attack label"].astype(str).str.lower()
            .isin({"true", "1"})
        )
    else:
        df["Unseen"] = False

    df["Default detected"] = df["Default prediction"].eq("ATTACK")
    df["Calibrated detected"] = df["Calibrated prediction"].eq("ATTACK")
    frames.append(df)

if len(frames) < 2:
    raise SystemExit(
        "Need predictions from at least two seeds. "
        "Check that the three experiment runs completed."
    )

data = pd.concat(frames, ignore_index=True)

# Calculate each attack's recall independently for each run.
keys = ["Test file", "Actual label", "Model", "Seed"]

by_run = data.groupby(keys).agg(
    Records=("Actual label", "size"),
    Default_recall_pct=("Default detected", lambda x: 100 * x.mean()),
    Calibrated_recall_pct=("Calibrated detected", lambda x: 100 * x.mean()),
    Unseen=("Unseen", "max"),
).reset_index()

by_run.to_csv(
    RESULTS / "seed_attack_recall_by_run.csv", index=False
)

# Summarize the mean and variation across seeds.
summary = by_run.groupby(
    ["Test file", "Actual label", "Model", "Unseen"]
).agg(
    Runs=("Seed", "nunique"),
    Mean_records=("Records", "mean"),
    Default_recall_mean=("Default_recall_pct", "mean"),
    Default_recall_SD=("Default_recall_pct", "std"),
    Calibrated_recall_mean=("Calibrated_recall_pct", "mean"),
    Calibrated_recall_SD=("Calibrated_recall_pct", "std"),
).reset_index()

summary = summary.sort_values(
    ["Unseen", "Calibrated_recall_mean"],
    ascending=[False, True],
    na_position="last"
)

out = RESULTS / "seed_attack_recall_summary.csv"
summary.to_csv(out, index=False)

print("\nATTACK DETECTION STABILITY ACROSS RANDOM SEEDS")
print(summary.round(2).to_string(index=False))
print("\nSaved:", RESULTS / "seed_attack_recall_by_run.csv")
print("Saved:", out)
print(
    "\nRecall is the percentage of sampled records for an attack label "
    "flagged as ATTACK. SD measures variation across seeds; a high SD "
    "means the result is less stable. These are offline dataset results."
)
