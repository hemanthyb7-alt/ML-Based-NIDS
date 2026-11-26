from pathlib import Path
import pandas as pd

folder = Path.home() / "ml-nids/data/raw/MachineLearningCVE"
files = sorted(folder.rglob("*.csv"))

if not files:
    print("No CSV files found in:", folder)
    raise SystemExit

print("CSV files found:", len(files))

for file in files:
    print("\n" + "=" * 50)
    print("File:", file.name)

    header = pd.read_csv(file, nrows=0, low_memory=False)

    label_col = next(
        (c for c in header.columns
         if str(c).strip().lstrip("\ufeff").lower() == "label"),
        None
    )

    if label_col is None:
        print("Label column not found.")
        print("Columns:", list(header.columns))
        continue

    counts = {}

    for chunk in pd.read_csv(
        file,
        usecols=[label_col],
        chunksize=100_000,
        low_memory=False
    ):
        labels = chunk[label_col].astype(str).str.strip()
        values = labels.value_counts()

        for label, count in values.items():
            counts[label] = counts.get(label, 0) + int(count)

    print("Total records:", sum(counts.values()))
    print("Labels and record counts:")

    for label, count in sorted(
        counts.items(), key=lambda item: item[1], reverse=True
    ):
        print(f"{label}: {count}")
