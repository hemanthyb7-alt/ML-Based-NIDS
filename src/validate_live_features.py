from pathlib import Path
import numpy as np
import pandas as pd
import joblib

ROOT = Path.home() / "ml-nids"
DATA_DIR = ROOT / "data/raw/MachineLearningCVE"
LIVE_CSV = ROOT / "results/live/live_flows.csv"
MODEL_FILE = ROOT / "models/baseline_nids.joblib"
AUDIT_FILE = ROOT / "results/live/feature_mapping_audit.csv"
OUTPUT_FILE = ROOT / "results/live/feature_range_check.csv"

if not LIVE_CSV.exists() or not AUDIT_FILE.exists():
    raise SystemExit("Live CSV or feature mapping audit is missing.")

saved = joblib.load(MODEL_FILE)
features = saved["feature_columns"]

audit = pd.read_csv(AUDIT_FILE)
audit = audit.set_index("Model feature")

valid_methods = {
    "exact", "normalised name", "known alias", "verified duplicate"
}

if not all(f in audit.index for f in features):
    raise SystemExit("The audit does not cover every model feature.")

if not audit.loc[features, "Mapping method"].isin(valid_methods).all():
    raise SystemExit(
        "Some features remain unresolved. Do not continue."
    )

# Map live columns into the model's expected feature names.
live_raw = pd.read_csv(LIVE_CSV, low_memory=False)
live_data = pd.DataFrame(index=live_raw.index)

for feature in features:
    source = audit.loc[feature, "Live CSV column"]

    if source not in live_raw.columns:
        raise SystemExit(f"Live column missing: {source}")

    live_data[feature] = pd.to_numeric(
        live_raw[source], errors="coerce"
    )

live_data = live_data.replace([np.inf, -np.inf], np.nan)

print("Live flow records:", len(live_data))
print("Expected model features:", len(features))

if len(live_data) < 100:
    print(
        "WARNING: Fewer than 100 live flows. "
        "Treat the comparison as preliminary."
    )

# Gather a manageable sample from each original CSV.
# Sampling is spread across chunks to avoid using only the first rows.
reference_parts = []

for file in sorted(DATA_DIR.rglob("*.csv")):
    print("Sampling reference data:", file.name)

    header = pd.read_csv(file, nrows=0, low_memory=False)
    cleaned_to_raw = {}

    for col in header.columns:
        cleaned = str(col).strip().lstrip("\ufeff")
        cleaned_to_raw[cleaned] = col

    available = [f for f in features if f in cleaned_to_raw]

    if len(available) != len(features):
        print(
            "  Skipped: feature columns differ; available:",
            len(available)
        )
        continue

    raw_columns = [cleaned_to_raw[f] for f in features]
    parts = []

    for chunk_no, chunk in enumerate(
        pd.read_csv(
            file,
            usecols=raw_columns,
            chunksize=50000,
            low_memory=False
        )
    ):
        chunk.columns = [
            str(c).strip().lstrip("\ufeff")
            for c in chunk.columns
        ]

        sample = chunk.sample(
            n=min(200, len(chunk)),
            random_state=100 + chunk_no
        )

        parts.append(sample)

    if parts:
        file_sample = pd.concat(parts, ignore_index=True)

        if len(file_sample) > 3000:
            file_sample = file_sample.sample(
                n=3000, random_state=42
            )

        reference_parts.append(file_sample)

if not reference_parts:
    raise SystemExit("Could not create reference samples.")

reference = pd.concat(reference_parts, ignore_index=True)

for col in features:
    reference[col] = pd.to_numeric(
        reference[col], errors="coerce"
    )

reference = reference.replace([np.inf, -np.inf], np.nan)

# Compare feature ranges, missingness and robust quantiles.
rows = []

for feature in features:
    ref = reference[feature].dropna().to_numpy(dtype=float)
    cur = live_data[feature].dropna().to_numpy(dtype=float)

    if len(ref) == 0 or len(cur) == 0:
        rows.append({
            "Feature": feature,
            "Reference rows": len(ref),
            "Live rows": len(cur),
            "Reference median": np.nan,
            "Live median": np.nan,
            "Reference p0.5": np.nan,
            "Reference p99.5": np.nan,
            "Live outside reference range (%)": np.nan,
            "Status": "INSUFFICIENT VALUES"
        })
        continue

    lower, upper = np.quantile(ref, [0.005, 0.995])
    outside = np.mean((cur < lower) | (cur > upper)) * 100

    # A warning only: different real traffic can legitimately
    # lie outside benchmark feature quantiles.
    status = (
        "REVIEW RANGE"
        if outside > 20
        else "RANGE OK"
    )

    rows.append({
        "Feature": feature,
        "Reference rows": len(ref),
        "Live rows": len(cur),
        "Reference median": np.median(ref),
        "Live median": np.median(cur),
        "Reference p0.5": lower,
        "Reference p99.5": upper,
        "Live outside reference range (%)": outside,
        "Status": status
    })

result = pd.DataFrame(rows).sort_values(
    "Live outside reference range (%)",
    ascending=False,
    na_position="first"
)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUTPUT_FILE, index=False)

print("\nTOP 20 FEATURES TO REVIEW")
print(
    result.head(20).round(4).to_string(index=False)
)

print("\nFeature value counts:")
print(result["Status"].value_counts().to_string())

print("\nFull report saved to:")
print(OUTPUT_FILE)

print(
    "\nIMPORTANT: Range similarity is not proof of equivalent "
    "feature definitions. Do not treat predictions as trustworthy "
    "until the extraction calculations and units have been checked."
)
