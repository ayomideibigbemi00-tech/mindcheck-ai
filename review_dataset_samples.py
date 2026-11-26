
import csv
import random

filename = "my_mental_health_dataset.csv"

# Store examples according to their label combinations
groups = {
    (0, 0): [],
    (0, 1): [],
    (1, 0): [],
    (1, 1): []
}

# Read the dataset
with open(filename, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        depression = int(row["depression"])
        anxiety = int(row["anxiety"])

        groups[(depression, anxiety)].append(row)

# Display five examples from each group
print("DATASET LABEL REVIEW")
print("====================")

random.seed(42)

for labels, records in groups.items():
    print(f"\nDepression={labels[0]}, Anxiety={labels[1]}")
    print("-" * 45)

    samples = random.sample(records, min(5, len(records)))

    for item in samples:
        print(f"ID: {item['id']}")
        print(f"Text: {item['text']}")
        print()
