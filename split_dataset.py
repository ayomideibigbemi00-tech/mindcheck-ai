

import csv
import random

filename = "my_mental_health_dataset.csv"

# Make the random split reproducible
random.seed(42)

# Store records by their label combinations
groups = {
    (0, 0): [],
    (0, 1): [],
    (1, 0): [],
    (1, 1): []
}

# Read the original dataset
with open(filename, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        depression = int(row["depression"])
        anxiety = int(row["anxiety"])

        groups[(depression, anxiety)].append(row)

# Prepare the three datasets
training_data = []
validation_data = []
testing_data = []

# Split each label group separately
for labels, records in groups.items():

    random.shuffle(records)

    training_data.extend(records[:15])
    validation_data.extend(records[15:20])
    testing_data.extend(records[20:25])

# Define the CSV column headings
fieldnames = [
    "id",
    "text",
    "depression",
    "anxiety",
    "source"
]

# Save each dataset
datasets = {
    "train.csv": training_data,
    "validation.csv": validation_data,
    "test.csv": testing_data
}

for output_file, records in datasets.items():

    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(records)

# Display the results
print("DATASET SPLITTING COMPLETED")
print("---------------------------")

print("Training records:", len(training_data))
print("Validation records:", len(validation_data))
print("Testing records:", len(testing_data))

print("\nFiles created:")
for output_file in datasets:
    print(output_file)
