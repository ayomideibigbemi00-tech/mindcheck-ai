
import pandas as pd
from pathlib import Path

# Location where the ANGST dataset will be stored
dataset_path = Path(r"C:\Users\User\Downloads\ANGST")

# Check whether the folder exists
if not dataset_path.exists():
    print("Dataset folder has not been created yet.")

else:
    print("DATASET FILE INSPECTION")

    # Find all files inside the dataset folder
    for file in sorted(dataset_path.rglob("*")):

        if file.is_file():
            print("\nFILE:", file.name)

            # Inspect CSV structure without displaying participant text
            if file.suffix.lower() == ".csv":
                df = pd.read_csv(file, nrows=0)

                print("COLUMNS:", df.columns.tolist())
                print("NUMBER OF COLUMNS:", len(df.columns))

    print("\nINSPECTION COMPLETED")
