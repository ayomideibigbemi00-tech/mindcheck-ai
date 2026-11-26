import pandas as pd
from pathlib import Path

base_path = Path(r"C:\Users\User\Downloads\data")

# Inspect CSV column names without displaying personal text
for folder in ["condition", "control"]:

    folder_path = base_path / folder

    print(f"\n{folder.upper()} FILES")

    for file in sorted(folder_path.glob("*.csv"))[:3]:

        df = pd.read_csv(file, nrows=0)

        print("\nFile:", file.name)
        print("Columns:", df.columns.tolist())

# Inspect the scores file
scores_path = base_path / "scores.csv"

scores = pd.read_csv(scores_path, nrows=5)

print("\nSCORES FILE")
print("Columns:", scores.columns.tolist())
print("Data types:")
print(scores.dtypes)

