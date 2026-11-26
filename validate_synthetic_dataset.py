
import csv

filename = "my_mental_health_dataset.csv"

with open(filename, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    records = list(reader)

print("DATASET QUALITY REPORT")
print("----------------------")

# Check total records
print("Total records:", len(records))

# Check for missing values
missing = 0

for row in records:
    if not row["text"].strip():
        missing += 1

print("Missing text entries:", missing)

# Check for duplicate text
texts = [row["text"].strip().lower() for row in records]
duplicates = len(texts) - len(set(texts))

print("Duplicate texts:", duplicates)

# Check label validity
invalid_labels = 0

for row in records:
    if row["depression"] not in ["0", "1"]:
        invalid_labels += 1

    if row["anxiety"] not in ["0", "1"]:
        invalid_labels += 1

print("Invalid label values:", invalid_labels)

# Check source documentation
wrong_source = sum(
    1 for row in records if row["source"] != "synthetic"
)

print("Incorrect source entries:", wrong_source)

print("\nQUALITY CHECK COMPLETED")
