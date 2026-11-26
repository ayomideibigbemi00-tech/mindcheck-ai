
import csv
from pathlib import Path

# Select our current project dataset
file_name = "project_dataset.csv"

file_path = Path(file_name)

# Check whether the file exists
if not file_path.exists():
    print("Dataset file not found.")

else:
    with open(file_path, "r", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        # Get the column names
        columns = reader.fieldnames or []

        # Count the rows and missing values
        total_rows = 0
        missing_values = {
            column: 0 for column in columns
        }

        for row in reader:
            total_rows += 1

            for column in columns:
                value = row.get(column)

                if value is None or not str(value).strip():
                    missing_values[column] += 1

    # Display the inspection report
    print("\nDATASET INSPECTION REPORT")
    print("-------------------------")

    print("File name:", file_name)
    print("Columns:", columns)
    print("Total rows:", total_rows)

    print("\nMISSING VALUES")

    for column, count in missing_values.items():
        print(column, ":", count)
