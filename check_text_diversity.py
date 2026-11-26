
import csv
import re
from collections import Counter

filename = "my_mental_health_dataset.csv"

texts = []

with open(filename, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        texts.append(row["text"].lower())

all_words = []

for text in texts:
    words = re.findall(r"\b[a-z']+\b", text)
    all_words.extend(words)

unique_words = set(all_words)

print("TEXT DIVERSITY REPORT")
print("---------------------")

print("Total sentences:", len(texts))
print("Total words:", len(all_words))
print("Unique words:", len(unique_words))

if all_words:
    diversity = len(unique_words) / len(all_words) * 100
    print("Vocabulary diversity:", round(diversity, 2), "%")

# Display the 10 most common words
word_counts = Counter(all_words)

print("\nMost common words:")
for word, count in word_counts.most_common(10):
    print(word, ":", count)
