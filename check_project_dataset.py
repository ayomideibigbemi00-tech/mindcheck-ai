
import csv
from collections import Counter

valid_examples = []
label_counts = Counter()
invalid_rows = 0

with open("project_dataset.csv", "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    required_columns = {
        "text", "depression", "anxiety", "source"
    }

    if not required_columns.issubset(reader.fieldnames or []):
        print("Dataset columns are incomplete.")

    else:
        for row in reader:
            text = (row.get("text") or "").strip()
            depression = (row.get("depression") or "").strip()
            anxiety = (row.get("anxiety") or "").strip()
            source = (row.get("source") or "").strip()

            if not text and not depression and not anxiety and not source:
                continue

            if (
                text
                and depression in ["0", "1"]
                and anxiety in ["0", "1"]
                and source
            ):
                valid_examples.append(row)

                combination = (depression, anxiety)
                label_counts[combination] += 1

            else:
                invalid_rows += 1

print("\nPROJECT DATASET REPORT")
print("----------------------")

print("Valid examples:", len(valid_examples))
print("Invalid rows:", invalid_rows)

print("\nLABEL DISTRIBUTION")

categories = {
    ("1", "0"): "Depression only",
    ("0", "1"): "Anxiety only",
    ("1", "1"): "Both",
    ("0", "0"): "Neither"
}

for combination, description in categories.items():
    print(description, ":", label_counts[combination])

