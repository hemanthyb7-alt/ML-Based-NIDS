from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "ml-nids"
RESULTS = ROOT / "results"

prediction_file = RESULTS / "cross_file_predictions.csv"
drift_file = RESULTS / "benign_traffic_drift.csv"

# ---------------------------------------
# Graph 1: Detection rate by traffic label
# ---------------------------------------
if prediction_file.exists():
    df = pd.read_csv(prediction_file)

    required = {
        "Actual label", "RF prediction", "Combined decision"
    }

    if not required.issubset(df.columns):
        raise SystemExit("Prediction CSV is missing required columns.")

    df["RF flagged"] = (
        df["RF prediction"].astype(str).str.upper() == "ATTACK"
    )

    df["Combined flagged"] = (
        df["Combined decision"].astype(str).str.upper()
        == "SUSPICIOUS"
    )

    rows = []

    for label, group in df.groupby("Actual label"):
        actual = str(label).strip().upper()
        benign = actual in {"BENIGN", "NORMAL"}

        rows.append({
            "Label": (
                "BENIGN (false alerts)"
                if benign else actual
            ),
            "RF rate": 100 * group["RF flagged"].mean(),
            "Combined rate": 100 * group["Combined flagged"].mean()
        })

    rates = pd.DataFrame(rows).sort_values("Combined rate")

    ax = rates.set_index("Label")[["RF rate", "Combined rate"]].plot(
        kind="barh", figsize=(11, 8), width=0.8
    )

    ax.set_xlabel("Flagged records (%)")
    ax.set_ylabel("Actual traffic label")
    ax.set_title("NIDS Detection by Label: RF vs Combined")
    ax.legend(["Random Forest", "Combined detector"])
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()

    output = RESULTS / "detection_by_label.png"
    plt.savefig(output, dpi=160)
    plt.close()

    print("Saved:", output)
else:
    print("Missing:", prediction_file)

# ---------------------------------------
# Graph 2: Largest feature distribution
# shifts
# ---------------------------------------
if drift_file.exists():
    drift = pd.read_csv(drift_file)
    drift["PSI"] = pd.to_numeric(drift["PSI"], errors="coerce")

    top = (
        drift.dropna(subset=["PSI"])
        .sort_values("PSI", ascending=False)
        .head(15)
        .sort_values("PSI")
    )

    if not top.empty:
        ax = top.plot(
            x="Feature",
            y="PSI",
            kind="barh",
            legend=False,
            figsize=(10, 7)
        )

        ax.set_xlabel("Population Stability Index (PSI)")
        ax.set_ylabel("Network-flow feature")
        ax.set_title("Top 15 Feature Distribution Shifts")
        ax.grid(axis="x", alpha=0.25)

        plt.tight_layout()

        output = RESULTS / "psi_top15.png"
        plt.savefig(output, dpi=160)
        plt.close()

        print("Saved:", output)

        print("\nMaximum PSI:", round(drift["PSI"].max(), 4))
        print("Median PSI:", round(drift["PSI"].median(), 4))
        print(
            "Features with PSI >= 0.10:",
            int((drift["PSI"] >= 0.10).sum())
        )
    else:
        print("No valid PSI values found.")
else:
    print("Missing:", drift_file)

print("\nGraph generation complete.")
