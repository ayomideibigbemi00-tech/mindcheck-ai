import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# ==========================================
# 1. CONFIGURATION
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "project_dataset.csv"
OUTPUT_DIR = BASE_DIR / "trained_distilbert"
TEST_SPLIT_PATH = BASE_DIR / "test_split.csv"

MODEL_NAME = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 160
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
THRESHOLD = 0.5
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"
print(f"PROCESSING DEVICE: {device} | MODEL: {MODEL_NAME} | FP16: {use_amp}")

# ==========================================
# 2. LOAD & VALIDATE DATASET
# ==========================================
df = pd.read_csv(DATASET_PATH)
required_columns = ["text", "depression", "anxiety"]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

df = df.dropna(subset=required_columns).copy()
df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"] != ""]

for col in ["depression", "anxiety"]:
    df[col] = pd.to_numeric(df[col], errors="raise").astype(int)
    if not df[col].isin([0, 1]).all():
        raise ValueError(f"Column '{col}' must contain only 0 and 1.")

if len(df) < 20:
    raise ValueError("At least 20 valid records are required for train/val/test splits.")

print(f"VALID RECORDS: {len(df)}")
print("LABEL COUNTS:\n", df[["depression", "anxiety"]].sum())

# ==========================================
# 3. TRAIN / VAL / TEST SPLIT (80 / 10 / 10)
# ==========================================
strat_key = df["depression"].astype(str) + "_" + df["anxiety"].astype(str)
stratify_arg = strat_key if strat_key.value_counts().min() >= 3 else None

train_df, temp_df = train_test_split(
    df, test_size=0.2, random_state=SEED, stratify=stratify_arg
)

temp_strat = temp_df["depression"].astype(str) + "_" + temp_df["anxiety"].astype(str)
temp_strat_arg = temp_strat if temp_strat.value_counts().min() >= 2 else None

val_df, test_df = train_test_split(
    temp_df, test_size=0.5, random_state=SEED, stratify=temp_strat_arg
)

test_df.to_csv(TEST_SPLIT_PATH, index=False)
print(f"SPLITS -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

# ==========================================
# 4. DATASET & DATALOADERS
# ==========================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


class MentalHealthDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoded = tokenizer(
            self.texts[idx],
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float32),
        }


train_dataset = MentalHealthDataset(
    train_df["text"].tolist(), train_df[["depression", "anxiety"]].values
)
val_dataset = MentalHealthDataset(
    val_df["text"].tolist(), val_df[["depression", "anxiety"]].values
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ==========================================
# 5. MODEL, GENTLE CLASS WEIGHTS, OPTIMIZER
# ==========================================
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    problem_type="multi_label_classification",
)
model.to(device)

# Gentle pos_weight (capped at 2.5x) to boost recall without causing false positives
y_train_np = train_df[["depression", "anxiety"]].values
pos_counts = np.maximum(y_train_np.sum(axis=0), 1)
neg_counts = len(y_train_np) - pos_counts
raw_weights = neg_counts / pos_counts
capped_weights = np.clip(raw_weights, 1.0, 2.5)
pos_weight = torch.tensor(capped_weights, dtype=torch.float32, device=device)
print("Using pos_weight:", capped_weights.round(2))

loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)

total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(0.1 * total_steps),
    num_training_steps=total_steps,
)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

# ==========================================
# 6. TRAINING & VALIDATION LOOP
# ==========================================
best_val_f1 = -1.0

for epoch in range(EPOCHS):
    model.train()
    total_train_loss = 0.0

    for batch in train_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        targets = batch["labels"].to(device)

        optimizer.zero_grad()

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = loss_fn(outputs.logits, targets)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_train_loss += loss.item()

    avg_train_loss = total_train_loss / len(train_loader)

    # Validation
    model.eval()
    total_val_loss = 0.0
    val_preds, val_targets = [], []

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["labels"].to(device)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = loss_fn(outputs.logits, targets)

            total_val_loss += loss.item()
            probs = torch.sigmoid(outputs.logits)
            preds = (probs >= THRESHOLD).int()

            val_preds.extend(preds.cpu().tolist())
            val_targets.extend(targets.cpu().int().tolist())

    avg_val_loss = total_val_loss / len(val_loader)
    val_f1 = f1_score(val_targets, val_preds, average="macro", zero_division=0)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Val Loss: {avg_val_loss:.4f} | "
        f"Val Macro-F1: {val_f1:.4f}"
    )

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)

        metadata = {
            "model_name": MODEL_NAME,
            "max_length": MAX_LENGTH,
            "threshold": THRESHOLD,
            "best_val_macro_f1": round(float(best_val_f1), 4),
            "labels": ["depression", "anxiety"],
        }
        with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        print(f"  -> Saved new best model to {OUTPUT_DIR.name}/ (Macro-F1: {best_val_f1:.4f})")

print("\nTRAINING COMPLETED. Run evaluate_transformer.py next.")
