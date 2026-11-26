from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.home() / "ml-nids"
DATA_DIR = ROOT / "data/raw/MachineLearningCVE"

TEST_TOKEN = "wednesday-workinghours"
BENIGN = {"BENIGN", "NORMAL"}
CHUNK_SIZE = 50000
MAX_PER_FILE = 1500
SAMPLE_PER_CHUNK = 100

EXCLUDED = {
    "label", "_label_norm", "timestamp",
    "flow id", "src ip", "dst ip",
    "source ip", "destination ip",
    "src addr", "dst addr",
    "source address", "destination address"
}


def load_benign_sample(path):
    """Sample benign records without loading the whole CSV at once."""
    pieces = []

    for chunk_no, chunk in enumerate(
        pd.read_csv(path, chunksize=CHUNK_SIZE, low_memory=False)
    ):
        chunk.columns = [
            str(c).strip().lstrip("\ufeff")
            for c in chunk.columns
        ]

        label_col = next(
            (c for c in chunk.columns if c.lower() == "label"),
            None
        )

        if label_col is None:
            raise ValueError(f"No Label column in {path.name}")

        labels = chunk[label_col].astype(str).str.strip().str.upper()
        part = chunk.loc[labels.isin(BENIGN)].copy()

        if not part.empty:
            part["_label_norm"] = labels.loc[part.index]

            part = part.sample(
                n=min(SAMPLE_PER_CHUNK, len(part)),
                random_state=42 + chunk_no
            )

            pieces.append(part)

    if not pieces:
        return pd.DataFrame()

    result = pd.concat(pieces, ignore_index=True)

    if len(result) > MAX_PER_FILE:
        result = result.sample(
            n=MAX_PER_FILE, random_state=42
        ).reset_index(drop=True)

    return result


def calculate_psi(reference, current):
    """Calculate PSI using bins determined by reference data."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]

    if len(reference) < 20 or len(current) < 20:
        return np.nan

    unique_values = np.unique(reference)

    if len(unique_values) == 1:
        value = unique_values[0]
        delta = max(abs(value) * 1e-6, 1e-6)
        edges = np.array([
            -np.inf, value - delta, value + delta, np.inf
        ])
    elif len(unique_values) <= 10:
        midpoints = (
            unique_values[:-1] / 2
            + unique_values[1:] / 2
        )
        edges = np.concatenate(([-np.inf], midpoints, [np.inf]))
    else:
        quantiles = np.unique(
            np.quantile(reference, np.linspace(0, 1, 11))
        )
        edges = np.concatenate(
            ([-np.inf], quantiles[1:-1], [np.inf])
        )

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    epsilon = 1e-6

    ref_prop = (
        ref_counts + epsilon
    ) / (ref_counts.sum() + epsilon * len(ref_counts))

    cur_prop = (
        cur_counts + epsilon
    ) / (cur_counts.sum() + epsilon * len(cur_counts))

    return float(
        np.sum((cur_prop - ref_prop) * np.log(cur_prop / ref_prop))
    )


# Find training-reference files and the held-out Wednesday file.
files = sorted(DATA_DIR.rglob("*.csv"))

test_files = [
    f for f in files if TEST_TOKEN in f.name.lower()
]

if len(test_files) != 1:
    raise SystemExit(
        f"Expected one Wednesday file, found {len(test_files)}."
    )

test_file = test_files[0]
reference_files = [f for f in files if f != test_file]

print("Reference files:", len(reference_files))
print("Current comparison file:", test_file.name)

reference_parts = []

for file in reference_files:
    print("Sampling benign traffic:", file.name)
    sample = load_benign_sample(file)

    if not sample.empty:
        reference_parts.append(sample)

if not reference_parts:
    raise SystemExit("No benign reference records found.")

print("Sampling Wednesday benign traffic...")
current = load_benign_sample(test_file)

if current.empty:
    raise SystemExit("No benign records found in Wednesday file.")

reference = pd.concat(reference_parts, ignore_index=True)

# Retain common features and exclude metadata.
features = [
    c for c in reference.columns
    if c in current.columns
    and c.strip().lower() not in EXCLUDED
    and "timestamp" not in c.strip().lower()
    and not c.strip().lower().startswith("unnamed:")
]

X_ref = reference[features].apply(pd.to_numeric, errors="coerce")
X_cur = current[features].apply(pd.to_numeric, errors="coerce")

X_ref = X_ref.replace([np.inf, -np.inf], np.nan)
X_cur = X_cur.replace([np.inf, -np.inf], np.nan)

# Exclude features with no usable reference values.
features = [
    c for c in features
    if X_ref[c].notna().any()
]

print("\nReference benign rows:", len(reference))
print("Wednesday benign rows:", len(current))
print("Candidate features:", len(features))

results = []

for feature in features:
    ref = X_ref[feature]
    cur = X_cur[feature]

    psi = calculate_psi(ref, cur)

    results.append({
        "Feature": feature,
        "PSI": psi,
        "Reference missing %": 100 * ref.isna().mean(),
        "Wednesday missing %": 100 * cur.isna().mean(),
        "Missing-rate change (pp)": 100 * (
            cur.isna().mean() - ref.isna().mean()
        )
    })

result = pd.DataFrame(results)
result = result.sort_values("PSI", ascending=False, na_position="last")

print("\nTop 15 features with the largest distribution changes:")
print(result.head(15).round(4).to_string(index=False))

output = ROOT / "results/benign_traffic_drift.csv"
output.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(output, index=False)

print("\nFull results saved to:", output)
print("Drift analysis completed.")
