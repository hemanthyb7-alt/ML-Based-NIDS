from pathlib import Path
import re
import numpy as np
import pandas as pd
import joblib

ROOT = Path.home() / "ml-nids"
DATA_DIR = ROOT / "data/raw/MachineLearningCVE"
LIVE_CSV = ROOT / "results/live/live_flows.csv"
MODEL_FILE = ROOT / "models/baseline_nids.joblib"
REPORT = ROOT / "results/live/feature_mapping_audit.csv"


def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


# Explicit mappings from the model's feature names to
# the names emitted by the live CICFlowMeter CSV.
ALIASES = {
    "Destination Port": "dst_port",
    "Total Fwd Packets": "tot_fwd_pkts",
    "Total Backward Packets": "tot_bwd_pkts",
    "Total Length of Fwd Packets": "totlen_fwd_pkts",
    "Total Length of Bwd Packets": "totlen_bwd_pkts",
    "Fwd Packet Length Max": "fwd_pkt_len_max",
    "Fwd Packet Length Min": "fwd_pkt_len_min",
    "Fwd Packet Length Mean": "fwd_pkt_len_mean",
    "Fwd Packet Length Std": "fwd_pkt_len_std",
    "Bwd Packet Length Max": "bwd_pkt_len_max",
    "Bwd Packet Length Min": "bwd_pkt_len_min",
    "Bwd Packet Length Mean": "bwd_pkt_len_mean",
    "Bwd Packet Length Std": "bwd_pkt_len_std",
    "Flow Bytes/s": "flow_byts_s",
    "Flow Packets/s": "flow_pkts_s",
    "Fwd IAT Total": "fwd_iat_tot",
    "Bwd IAT Total": "bwd_iat_tot",
    "Fwd Header Length": "fwd_header_len",
    "Bwd Header Length": "bwd_header_len",
    "Fwd Packets/s": "fwd_pkts_s",
    "Bwd Packets/s": "bwd_pkts_s",
    "Min Packet Length": "pkt_len_min",
    "Max Packet Length": "pkt_len_max",
    "Avg Fwd Segment Size": "fwd_seg_size_avg",
    "Avg Bwd Segment Size": "bwd_seg_size_avg",
    "Fwd Avg Bytes/Bulk": "fwd_byts_b_avg",
    "Fwd Avg Packets/Bulk": "fwd_pkts_b_avg",
    "Fwd Avg Bulk Rate": "fwd_blk_rate_avg",
    "Bwd Avg Bytes/Bulk": "bwd_byts_b_avg",
    "Bwd Avg Packets/Bulk": "bwd_pkts_b_avg",
    "Bwd Avg Bulk Rate": "bwd_blk_rate_avg",
    "Subflow Fwd Packets": "subflow_fwd_pkts",
    "Subflow Fwd Bytes": "subflow_fwd_byts",
    "Subflow Bwd Packets": "subflow_bwd_pkts",
    "Subflow Bwd Bytes": "subflow_bwd_byts",
    "Init_Win_bytes_forward": "init_fwd_win_byts",
    "Init_Win_bytes_backward": "init_bwd_win_byts",
    "act_data_pkt_fwd": "fwd_act_data_pkts",
    "min_seg_size_forward": "fwd_seg_size_min",
    "Packet Length Mean": "pkt_len_mean",
    "Packet Length Std": "pkt_len_std",
    "Packet Length Variance": "pkt_len_var",
    "FIN Flag Count": "fin_flag_cnt",
    "SYN Flag Count": "syn_flag_cnt",
    "RST Flag Count": "rst_flag_cnt",
    "PSH Flag Count": "psh_flag_cnt",
    "ACK Flag Count": "ack_flag_cnt",
    "URG Flag Count": "urg_flag_cnt",
    "CWE Flag Count": "cwr_flag_count",
    "ECE Flag Count": "ece_flag_cnt",
    "Down/Up Ratio": "down_up_ratio",
    "Average Packet Size": "pkt_size_avg",
}

if not LIVE_CSV.exists():
    raise SystemExit(f"Live CSV not found: {LIVE_CSV}")

if not MODEL_FILE.exists():
    raise SystemExit(f"Model not found: {MODEL_FILE}")

saved = joblib.load(MODEL_FILE)
expected = saved["feature_columns"]
live_columns = list(pd.read_csv(LIVE_CSV, nrows=0).columns)

# Build an index that ignores case, spaces, underscores and punctuation.
index = {}
for column in live_columns:
    index.setdefault(norm(column), []).append(column)

# Verify whether the training CSV's .1 feature is a true duplicate.
files_checked = 0
duplicate_verified = True

for file in sorted(DATA_DIR.rglob("*.csv")):
    raw_columns = list(pd.read_csv(file, nrows=0).columns)
    clean_to_raw = {
        str(c).strip().lstrip("\ufeff"): c for c in raw_columns
    }

    a_raw = clean_to_raw.get("Fwd Header Length")
    b_raw = clean_to_raw.get("Fwd Header Length.1")

    if a_raw is None or b_raw is None:
        continue

    files_checked += 1

    for chunk in pd.read_csv(
        file,
        usecols=[a_raw, b_raw],
        chunksize=100000,
        low_memory=False
    ):
        chunk.columns = [
            str(c).strip().lstrip("\ufeff") for c in chunk.columns
        ]

        a = pd.to_numeric(chunk["Fwd Header Length"], errors="coerce")
        b = pd.to_numeric(chunk["Fwd Header Length.1"], errors="coerce")

        equal = (a.eq(b) | (a.isna() & b.isna())).all()

        if not equal:
            duplicate_verified = False
            break

    if not duplicate_verified:
        break

duplicate_verified = duplicate_verified and files_checked > 0

rows = []

for feature in expected:
    source = None
    method = "UNRESOLVED"

    # Exact or normalised name match first.
    if feature in live_columns:
        source, method = feature, "exact"
    elif len(index.get(norm(feature), [])) == 1:
        source, method = index[norm(feature)][0], "normalised name"
    else:
        # Explicit known alias.
        alias = ALIASES.get(feature)

        if alias and len(index.get(norm(alias), [])) == 1:
            source, method = index[norm(alias)][0], "known alias"

    # CIC-IDS2017 contains a verified duplicate column that
    # does not need to be separately extracted from live traffic.
    if feature == "Fwd Header Length.1":
        if duplicate_verified:
            candidates = index.get(norm("fwd_header_len"), [])
            if len(candidates) == 1:
                source, method = candidates[0], "verified duplicate"
            else:
                source, method = None, "UNRESOLVED"
        else:
            source, method = None, "UNRESOLVED: duplicate not verified"

    rows.append({
        "Model feature": feature,
        "Live CSV column": source or "",
        "Mapping method": method
    })

result = pd.DataFrame(rows)

# Check whether multiple training features reuse a source column.
for source, group in result[result["Live CSV column"] != ""].groupby(
    "Live CSV column"
):
    targets = set(group["Model feature"])

    permitted = (
        source in index.get(norm("fwd_header_len"), [])
        and duplicate_verified
        and targets == {"Fwd Header Length", "Fwd Header Length.1"}
    )

    if len(targets) > 1 and not permitted:
        result.loc[
            result["Live CSV column"] == source, "Mapping method"
        ] = "COLLISION"

REPORT.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(REPORT, index=False)

valid = {
    "exact", "normalised name", "known alias", "verified duplicate"
}
resolved = result["Mapping method"].isin(valid)

print("Training files checked for duplicate:", files_checked)
print("Duplicate verified:", duplicate_verified)
print("Model features expected:", len(expected))
print("Live CSV columns:", len(live_columns))
print("Features mapped:", int(resolved.sum()))
print("Unresolved/ambiguous/colliding:", int((~resolved).sum()))

problems = result[~resolved]
if not problems.empty:
    print("\nRemaining problems:")
    print(problems.to_string(index=False))

print("\nAudit saved to:", REPORT)
print("\nDo not trust live predictions until feature definitions and units")
print("have also been verified.")
