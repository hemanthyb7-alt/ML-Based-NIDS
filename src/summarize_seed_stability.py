from pathlib import Path
import pandas as pd

root = Path.home() / "ml-nids"
results = root / "results"

seeds = [42, 123, 2026]
frames = []

for seed in seeds:
    path = results / f"model_comparison_seed_{seed}.csv"

    if not path.exists():
        print(f"MISSING: {path}")
        continue

    df = pd.read_csv(path)
    if "Seed" not in df.columns:
        df["Seed"] = seed

    frames.append(df)
    print(f"Loaded seed {seed}: {len(df)} evaluation rows")

if len(frames) < 2:
    raise SystemExit(
        "At least two seed result files are required. "
        "Run the missing experiments first."
    )

data = pd.concat(frames, ignore_index=True)

metrics = [
    "ROC-AUC",
    "Average precision",
    "Default FPR (%)",
    "Calibrated FPR (%)",
    "Default attack recall (%)",
    "Calibrated attack recall (%)",
    "Calibrated unseen recall (%)",
]

for col in metrics:
    data[col] = pd.to_numeric(data[col], errors="coerce")

# Mean and standard deviation across seeds for each test file/model.
grouped = data.groupby(
    ["Test file", "Model"], dropna=False
)

summary = grouped.agg(
    Runs=("Seed", "nunique"),
    **{
        f"{metric} mean": (metric, "mean")
        for metric in metrics
    },
    **{
        f"{metric} SD": (metric, "std")
        for metric in metrics
    },
).reset_index()

by_file = results / "seed_stability_by_file.csv"
summary.to_csv(by_file, index=False)

# Average the per-file means and per-file SDs, giving each
# test capture equal weight rather than letting large files dominate.
mean_cols = [f"{m} mean" for m in metrics]
sd_cols = [f"{m} SD" for m in metrics]

overall = summary.groupby("Model")[mean_cols + sd_cols].mean()
overall_path = results / "seed_stability_overall.csv"
overall.to_csv(overall_path)

print("\nOVERALL RESULTS")
print(overall.round(3).to_string())

print("\nPER-FILE STABILITY: FPR AND ATTACK DETECTION")
display_cols = [
    "Test file", "Model", "Runs",
    "Calibrated FPR (%) mean",
    "Calibrated FPR (%) SD",
    "Calibrated attack recall (%) mean",
    "Calibrated attack recall (%) SD",
    "Calibrated unseen recall (%) mean",
    "Calibrated unseen recall (%) SD",
]
print(summary[display_cols].round(2).to_string(index=False))

print("\nSaved:", by_file)
print("Saved:", overall_path)
print(
    "\nSD is variation across random seeds for the same test file. "
    "NaN means a metric could not be calculated or there were too "
    "few valid values. This measures sampling/model stability, "
    "not real-world performance."
)
