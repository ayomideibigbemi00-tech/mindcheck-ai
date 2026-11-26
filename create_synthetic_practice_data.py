
import csv

# Fictional examples created for this academic project
data = [
    # Depression-related pattern only
    [1, "I've stopped looking forward to activities I used to enjoy.", 1, 0, "synthetic"],
    [2, "These days, I don't feel as interested in my usual hobbies.", 1, 0, "synthetic"],
    [3, "I've been feeling low lately, even when nothing particular happens.", 1, 0, "synthetic"],
    [4, "It has been difficult to find motivation for things I normally do.", 1, 0, "synthetic"],
    [5, "I don't get the same excitement from things I once enjoyed.", 1, 0, "synthetic"],

    # Anxiety-related pattern only
    [6, "I keep worrying about what might happen during tomorrow's presentation.", 0, 1, "synthetic"],
    [7, "My mind keeps going over all the things I still have to do.", 0, 1, "synthetic"],
    [8, "I find it difficult to relax when I think about upcoming exams.", 0, 1, "synthetic"],
    [9, "I worry about making mistakes even when I've prepared properly.", 0, 1, "synthetic"],
    [10, "I keep imagining different things that could go wrong.", 0, 1, "synthetic"],

    # Both patterns represented
    [11, "I've lost interest in my hobbies and keep worrying about the future.", 1, 1, "synthetic"],
    [12, "I have little motivation lately, and my mind is always full of worries.", 1, 1, "synthetic"],
    [13, "Things haven't felt enjoyable recently, and I worry about almost everything.", 1, 1, "synthetic"],
    [14, "I've been feeling low while constantly thinking about upcoming responsibilities.", 1, 1, "synthetic"],
    [15, "I don't enjoy my usual activities and find it hard to stop worrying.", 1, 1, "synthetic"],

    # Neither pattern represented
    [16, "I enjoyed learning a new skill today.", 0, 0, "synthetic"],
    [17, "My friends and I had a lovely time after class.", 0, 0, "synthetic"],
    [18, "I completed my assignment and felt satisfied with the result.", 0, 0, "synthetic"],
    [19, "I'm looking forward to the school holidays.", 0, 0, "synthetic"],
    [20, "Today I tried a new recipe and enjoyed making it.", 0, 0, "synthetic"]
]

# Create and save the CSV file
with open("my_mental_health_dataset.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow(["id", "text", "depression", "anxiety", "source"])
    writer.writerows(data)

print("DATASET CREATED SUCCESSFULLY")
print("Total examples:", len(data))

print("\nLabel distribution:")
for depression, anxiety in [(0, 0), (0, 1), (1, 0), (1, 1)]:
    count = sum(
        1 for row in data
        if row[2] == depression and row[3] == anxiety
    )
    print(f"Depression={depression}, Anxiety={anxiety}: {count}")

print("\nFirst five examples:")
for row in data[:5]:
    print(row)

