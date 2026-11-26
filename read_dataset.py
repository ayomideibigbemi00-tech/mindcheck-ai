
import csv

texts = []
labels = []
sources = []

with open("project_dataset.csv", "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        texts.append(row["text"])
        labels.append(row["label"])
        sources.append(row["source"])

print("Texts:", texts)
print("Labels:", labels)
print("Sources:", sources)
