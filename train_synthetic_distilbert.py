
import csv
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW


# 1. BASIC SETTINGS

PROJECT_FOLDER = Path(__file__).resolve().parent

MODEL_NAME = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 96
BATCH_SIZE = 4
EPOCHS = 3
LEARNING_RATE = 2e-5

random.seed(42)
torch.manual_seed(42)

device = torch.device("cpu")

print("PROCESSING DEVICE:", device)


# 2. LOAD CSV DATA

def load_csv(filename):
    file_path = PROJECT_FOLDER / filename

    with open(file_path, "r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


train_rows = load_csv("train.csv")
validation_rows = load_csv("validation.csv")
test_rows = load_csv("test.csv")

print("Training records:", len(train_rows))
print("Validation records:", len(validation_rows))
print("Testing records:", len(test_rows))


# 3. LOAD TOKENIZER

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# 4. PREPARE DATASET CLASS

class MentalHealthDataset(Dataset):

    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]

        text = row["text"]

        encoding = tokenizer(
            text,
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


# 5. CREATE DATA LOADERS

train_dataset = MentalHealthDataset(train_rows)
validation_dataset = MentalHealthDataset(validation_rows)
test_dataset = MentalHealthDataset(test_rows)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# 6. LOAD DISTILBERT CLASSIFIER

print("\nLoading DistilBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    problem_type="multi_label_classification"
)

model.to(device)


# 7. SET LOSS FUNCTION AND OPTIMIZER

loss_function = torch.nn.BCEWithLogitsLoss()

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# 8. TRAINING AND VALIDATION

best_validation_loss = float("inf")

for epoch in range(EPOCHS):

    model.train()
    total_training_loss = 0

    for batch in train_loader:

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        loss = loss_function(outputs.logits, labels)

        loss.backward()
        optimizer.step()

        total_training_loss += loss.item()

    average_training_loss = (
        total_training_loss / len(train_loader)
    )

    model.eval()
    total_validation_loss = 0

    with torch.no_grad():

        for batch in validation_loader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            loss = loss_function(outputs.logits, labels)

            total_validation_loss += loss.item()

    average_validation_loss = (
        total_validation_loss / len(validation_loader)
    )

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print("Training loss:", round(average_training_loss, 4))
    print("Validation loss:", round(average_validation_loss, 4))

    if average_validation_loss < best_validation_loss:

        best_validation_loss = average_validation_loss

        save_folder = PROJECT_FOLDER / "trained_synthetic_distilbert"

        model.save_pretrained(save_folder)
        tokenizer.save_pretrained(save_folder)

        print("Best model saved.")


# 9. LOAD BEST MODEL FOR FINAL TESTING

print("\nLoading best saved model for testing...")

save_folder = PROJECT_FOLDER / "trained_synthetic_distilbert"

model = AutoModelForSequenceClassification.from_pretrained(
    save_folder
)

model.to(device)
model.eval()

correct_predictions = torch.zeros(2)
total_predictions = 0
exact_matches = 0

with torch.no_grad():

    for batch in test_loader:

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        probabilities = torch.sigmoid(outputs.logits)

        predictions = (probabilities >= 0.5).float()

        correct_predictions += (
            predictions == labels
        ).sum(dim=0).cpu()

        exact_matches += (
            predictions == labels
        ).all(dim=1).sum().item()

        total_predictions += labels.size(0)


# 10. DISPLAY TEST RESULTS

print("\nFINAL TEST RESULTS")
print("------------------")

print(
    "Depression label accuracy:",
    round((correct_predictions[0].item() / total_predictions) * 100, 2),
    "%"
)

print(
    "Anxiety label accuracy:",
    round((correct_predictions[1].item() / total_predictions) * 100, 2),
    "%"
)

print(
    "Exact-match accuracy:",
    round((exact_matches / total_predictions) * 100, 2),
    "%"
)

print("\nTRAINING AND TESTING COMPLETED.")
