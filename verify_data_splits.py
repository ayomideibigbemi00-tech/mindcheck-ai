
import csv

files = ["train.csv", "validation.csv", "test.csv"]

for file_name in files:
    with open(file_name, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    print(f"\n{file_name}")
    print("--------------------")
    print("Total records:", len(rows))

    combinations = {}

    for row in rows:
        key = (row["depression"], row["anxiety"])
        combinations[key] = combinations.get(key, 0) + 1

    for labels, count in sorted(combinations.items()):
        print(f"Depression={labels[0]}, Anxiety={labels[1]}: {count}")
