from pathlib import Path
import pandas as pd

# Find CSV files inside the dataset folder
folder = Path.home() / "ml-nids/data/raw/MachineLearningCVE"
files = sorted(folder.rglob("*.csv"))

if not files:
    print("No CSV files found. Check your dataset folder.")
    raise SystemExit

# Select the first CSV file
file_path = files[0]

print("File:", file_path.name)

# Read only five rows for initial inspection
df = pd.read_csv(file_path, nrows=5, low_memory=False)

# Remove unnecessary spaces around column names
df.columns = df.columns.str.strip()

print("\nNumber of columns:", len(df.columns))

print("\nColumn names:")
for column in df.columns:
    print(column)

print("\nFirst three rows:")
print(df.head(3).to_string(index=False))

# Display sample labels if a label column exists
label_column = next(
    (col for col in df.columns if col.lower() == "label"),
    None
)

if label_column:
    print("\nSample labels:")
    print(df[label_column].tolist())
