
import csv
import os

filename = "my_mental_health_dataset.csv"

# 80 additional fictional examples
new_data = [
    # Depression-related pattern only (20)
    [21, "I used to enjoy weekends, but lately they feel like ordinary days.", 1, 0, "synthetic"],
    [22, "I have not felt interested in my favourite activities recently.", 1, 0, "synthetic"],
    [23, "Even after completing my tasks, I rarely feel satisfied.", 1, 0, "synthetic"],
    [24, "I have been finding it difficult to feel excited about anything.", 1, 0, "synthetic"],
    [25, "My usual hobbies have not been holding my attention lately.", 1, 0, "synthetic"],
    [26, "I often feel like I have no motivation to start my day.", 1, 0, "synthetic"],
    [27, "Things I once enjoyed now seem less interesting to me.", 1, 0, "synthetic"],
    [28, "I have been feeling emotionally drained and uninterested in activities.", 1, 0, "synthetic"],
    [29, "I find it hard to feel pleased about things I normally appreciate.", 1, 0, "synthetic"],
    [30, "My enthusiasm for my favourite activities has faded recently.", 1, 0, "synthetic"],
    [31, "I have been struggling to find enjoyment in my daily routine.", 1, 0, "synthetic"],
    [32, "I no longer look forward to activities I used to anticipate.", 1, 0, "synthetic"],
    [33, "Even when something good happens, I do not feel very excited.", 1, 0, "synthetic"],
    [34, "I have been feeling disconnected from activities I usually enjoy.", 1, 0, "synthetic"],
    [35, "It takes a lot of effort to get interested in my usual hobbies.", 1, 0, "synthetic"],
    [36, "I have not been feeling as enthusiastic about my goals lately.", 1, 0, "synthetic"],
    [37, "My days have felt less enjoyable than they used to.", 1, 0, "synthetic"],
    [38, "I struggle to find the motivation to do things I normally like.", 1, 0, "synthetic"],
    [39, "I have stopped looking forward to activities with my friends.", 1, 0, "synthetic"],
    [40, "Recently, very few things have made me feel genuinely interested.", 1, 0, "synthetic"],

    # Anxiety-related pattern only (20)
    [41, "I keep thinking about whether I prepared enough for my examination.", 0, 1, "synthetic"],
    [42, "I worry about what people might think when I share my opinions.", 0, 1, "synthetic"],
    [43, "My thoughts keep jumping from one possible problem to another.", 0, 1, "synthetic"],
    [44, "I feel uneasy whenever I have an important deadline approaching.", 0, 1, "synthetic"],
    [45, "I keep checking my work because I am afraid of making mistakes.", 0, 1, "synthetic"],
    [46, "Even during free time, I keep thinking about unfinished responsibilities.", 0, 1, "synthetic"],
    [47, "I find myself worrying about situations that have not happened yet.", 0, 1, "synthetic"],
    [48, "I get nervous when I have to speak in front of a group.", 0, 1, "synthetic"],
    [49, "I keep wondering whether I will manage everything on my schedule.", 0, 1, "synthetic"],
    [50, "I find it difficult to stop thinking about tomorrow's activities.", 0, 1, "synthetic"],
    [51, "Small uncertainties can keep my mind occupied for hours.", 0, 1, "synthetic"],
    [52, "I often imagine the worst outcome before an important event.", 0, 1, "synthetic"],
    [53, "I feel tense when I have several things to complete at once.", 0, 1, "synthetic"],
    [54, "I worry that I might disappoint people who depend on me.", 0, 1, "synthetic"],
    [55, "I keep replaying conversations to check whether I said something wrong.", 0, 1, "synthetic"],
    [56, "I find it hard to focus when I am thinking about upcoming events.", 0, 1, "synthetic"],
    [57, "I often worry about whether my plans will work out.", 0, 1, "synthetic"],
    [58, "Waiting for important news makes me feel very uneasy.", 0, 1, "synthetic"],
    [59, "I keep planning for problems that may never happen.", 0, 1, "synthetic"],
    [60, "My mind rarely feels settled when I have something important coming up.", 0, 1, "synthetic"],

    # Both patterns represented (20)
    [61, "I have lost interest in my hobbies and keep worrying about school.", 1, 1, "synthetic"],
    [62, "I rarely feel excited about things, and I constantly worry about what comes next.", 1, 1, "synthetic"],
    [63, "I have little motivation lately, while my thoughts are filled with worries.", 1, 1, "synthetic"],
    [64, "My usual activities feel less enjoyable, and I keep thinking about possible problems.", 1, 1, "synthetic"],
    [65, "I have been feeling low and worrying about my responsibilities at the same time.", 1, 1, "synthetic"],
    [66, "I struggle to enjoy time with friends because I keep thinking about my worries.", 1, 1, "synthetic"],
    [67, "I have stopped looking forward to things and worry about almost every decision.", 1, 1, "synthetic"],
    [68, "I find it difficult to stay motivated while constantly worrying about the future.", 1, 1, "synthetic"],
    [69, "My days feel less enjoyable, and I spend a lot of time worrying about mistakes.", 1, 1, "synthetic"],
    [70, "I feel less interested in my goals and nervous about whether I can achieve them.", 1, 1, "synthetic"],
    [71, "I have been feeling low while thinking repeatedly about upcoming challenges.", 1, 1, "synthetic"],
    [72, "I no longer enjoy my usual routine, and I keep worrying about what people think.", 1, 1, "synthetic"],
    [73, "I feel unmotivated and find it difficult to stop thinking about possible setbacks.", 1, 1, "synthetic"],
    [74, "Activities that once made me happy feel less enjoyable, and I worry constantly.", 1, 1, "synthetic"],
    [75, "I have been less interested in social activities and anxious about upcoming plans.", 1, 1, "synthetic"],
    [76, "I struggle to enjoy my achievements because I keep worrying about what is next.", 1, 1, "synthetic"],
    [77, "I feel emotionally drained and keep thinking about everything that might go wrong.", 1, 1, "synthetic"],
    [78, "I have little enthusiasm for my hobbies and worry about my future plans.", 1, 1, "synthetic"],
    [79, "I find it hard to enjoy my day while worrying about unfinished responsibilities.", 1, 1, "synthetic"],
    [80, "I have been less motivated and increasingly concerned about upcoming events.", 1, 1, "synthetic"],

    # Neither pattern represented (20)
    [81, "I spent the afternoon learning how to prepare a new meal.", 0, 0, "synthetic"],
    [82, "My classmates and I worked together on a school activity.", 0, 0, "synthetic"],
    [83, "I enjoyed listening to my favourite music on the way home.", 0, 0, "synthetic"],
    [84, "I completed my reading assignment before the deadline.", 0, 0, "synthetic"],
    [85, "I discovered a useful educational website today.", 0, 0, "synthetic"],
    [86, "My family and I watched a comedy together this evening.", 0, 0, "synthetic"],
    [87, "I tried a different route home and discovered a nice shop.", 0, 0, "synthetic"],
    [88, "I enjoyed practising a new skill with my classmates.", 0, 0, "synthetic"],
    [89, "I helped organise materials for our school presentation.", 0, 0, "synthetic"],
    [90, "I made a playlist containing songs I recently discovered.", 0, 0, "synthetic"],
    [91, "I spent some time arranging my desk and organising my books.", 0, 0, "synthetic"],
    [92, "I enjoyed trying a new activity during the weekend.", 0, 0, "synthetic"],
    [93, "Our group completed the presentation we had been preparing.", 0, 0, "synthetic"],
    [94, "I learned a new shortcut on my computer today.", 0, 0, "synthetic"],
    [95, "I visited a relative and enjoyed our conversation.", 0, 0, "synthetic"],
    [96, "I prepared my school materials for the coming week.", 0, 0, "synthetic"],
    [97, "I watched a documentary about technology and innovation.", 0, 0, "synthetic"],
    [98, "I enjoyed sharing ideas during our classroom discussion.", 0, 0, "synthetic"],
    [99, "I spent the evening reading an interesting story.", 0, 0, "synthetic"],
    [100, "I completed a small creative project in my free time.", 0, 0, "synthetic"]
]

# Read the existing dataset
with open(filename, "r", newline="", encoding="utf-8") as file:
    reader = csv.reader(file)
    existing_data = list(reader)

# Check that the file has the expected structure
expected_header = ["id", "text", "depression", "anxiety", "source"]

if not existing_data or existing_data[0] != expected_header:
    raise ValueError("The existing dataset has an unexpected header.")

existing_ids = {int(row[0]) for row in existing_data[1:]}

# Add only records whose IDs are not already present
records_to_add = [
    row for row in new_data
    if row[0] not in existing_ids
]

with open(filename, "a", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerows(records_to_add)

print("DATASET EXPANSION COMPLETED")
print("New records added:", len(records_to_add))
print("Total records now:", len(existing_data) - 1 + len(records_to_add))
