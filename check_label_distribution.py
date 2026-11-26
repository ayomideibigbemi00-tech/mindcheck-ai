
import csv

filename = "my_mental_health_dataset.csv"

counts = {
    (0, 0): 0,
    (0, 1): 0,
    (1, 0): 0,
    (1, 1): 0
}

with open(filename, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        depression = int(row["depression"])
        anxiety = int(row["anxiety"])

        counts[(depression, anxiety)] += 1

print("LABEL DISTRIBUTION REPORT")
print("-------------------------")

for labels, count in counts.items():
    print(
        f"Depression={labels[0]}, "
        f"Anxiety={labels[1]}: {count}"
    )
