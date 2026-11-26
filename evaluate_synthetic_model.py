
import csv
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# 1. FILE PATHS AND SETTINGS

PROJECT_FOLDER = Path(__file__).resolve().parent
MODEL_FOLDER = PROJECT_FOLDER / "trained_synthetic_distilbert"
TEST_FILE = PROJECT_FOLDER / "test.csv"

MAX_LENGTH = 96
BATCH_SIZE = 4

device = torch.device("cpu")


# 2. LOAD TEST DATA

with open(TEST_FILE, "r", encoding="utf-8", newline="") as file:
    test_rows = list(csv.DictReader(file))

print("TEST RECORDS:", len(test_rows))


# 3. LOAD SAVED TOKENIZER

tokenizer = AutoTokenizer.from_pretrained(MODEL_FOLDER)


# 4. PREPARE TEST DATASET

class TestDataset(Dataset):

    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]

        encoding = tokenizer(
            row["text"],
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        labels = torch.tensor(
            [
                float(row["depression"]),
                float(row["anxiety"])
            ],
            dtype=torch.float32
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": labels
        }


test_dataset = TestDataset(test_rows)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# 5. LOAD TRAINED MODEL

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_FOLDER
)

model.to(device)
model.eval()


# 6. COLLECT MODEL PREDICTIONS

all_predictions = []
all_labels = []

with torch.no_grad():

    for batch in test_loader:

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        labels = batch["labels"]

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        probabilities = torch.sigmoid(outputs.logits)

        predictions = (probabilities >= 0.5).int()

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.int().tolist())


# 7. CALCULATE EVALUATION METRICS

def evaluate_label(true_values, predicted_values):

    true_positive = 0
    true_negative = 0
    false_positive = 0
    false_negative = 0

    for actual, predicted in zip(true_values, predicted_values):

        if actual == 1 and predicted == 1:
            true_positive += 1

        elif actual == 0 and predicted == 0:
            true_negative += 1

        elif actual == 0 and predicted == 1:
            false_positive += 1

        elif actual == 1 and predicted == 0:
            false_negative += 1

    accuracy = (
        (true_positive + true_negative) / len(true_values)
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive > 0 else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative > 0 else 0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    return {
        "TP": true_positive,
        "TN": true_negative,
        "FP": false_positive,
        "FN": false_negative,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1_score
    }


# 8. DISPLAY RESULTS

print("\nMODEL EVALUATION REPORT")
print("=======================")

label_names = ["Depression", "Anxiety"]

for label_index, label_name in enumerate(label_names):

    actual_values = [
        row[label_index] for row in all_labels
    ]

    predicted_values = [
        row[label_index] for row in all_predictions
    ]

    results = evaluate_label(
        actual_values,
        predicted_values
    )

    print(f"\n{label_name.upper()} RESULTS")
    print("----------------------")

    for metric, value in results.items():

        if metric in ["Accuracy", "Precision", "Recall", "F1-score"]:
            print(f"{metric}: {value * 100:.2f}%")
        else:
            print(f"{metric}: {value}")


# 9. EXACT-MATCH ACCURACY

exact_matches = sum(
    actual == predicted
    for actual, predicted in zip(all_labels, all_predictions)
)

exact_match_accuracy = exact_matches / len(all_labels)

print("\nEXACT-MATCH ACCURACY")
print("--------------------")
print(f"{exact_match_accuracy * 100:.2f}%")

print("\nMODEL EVALUATION COMPLETED.")
