import pandas as pd
from pathlib import Path

# Locate the project dataset
file_path = Path(__file__).parent / "project_dataset.csv"

# Read the dataset
df = pd.read_csv(file_path)

print("DATASET VALIDATION")
print("------------------")

# Check the required columns
required_columns = [
    "text",
    "depression",
    "anxiety",
    "source"
]

for column in required_columns:
    if column in df.columns:
        print(column, "FOUND")
    else:
        print(column, "MISSING")

# Stop if required columns are missing
if not all(column in df.columns for column in required_columns):
    raise ValueError("Dataset columns are incomplete.")

# Check the number of records
print("\nTOTAL RECORDS:", len(df))

if df.empty:
    print("No training records available yet.")
else:
    # Check missing values
    print("\nMISSING VALUES:")
    print(df[required_columns].isnull().sum())

    # Check that labels contain only 0 and 1
    for column in ["depression", "anxiety"]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

        valid = df[column].isin([0, 1]).all()
        print(column, "LABELS VALID:", valid)

    # Count each label
    print("\nDEPRESSION LABEL COUNTS:")
    print(df["depression"].value_counts())

    print("\nANXIETY LABEL COUNTS:")
    print(df["anxiety"].value_counts())