import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ==========================================
# 1. LOAD SAVED DISTILBERT MODEL
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "trained_distilbert"
TEST_PATH = BASE_DIR / "test_split.csv"
BATCH_SIZE = 32

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(MODEL_DIR / "metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

max_length = metadata["max_length"]
threshold = metadata["threshold"]

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()

print(f"Loaded DistilBERT from '{MODEL_DIR.name}' on {device} (threshold={threshold})")

# ==========================================
# 2. LOAD TEST DATASET
# ==========================================
df = pd.read_csv(TEST_PATH).dropna(subset=["text", "depression", "anxiety"])
texts = df["text"].astype(str).tolist()
Y_test = torch.tensor(df[["depression", "anxiety"]].values, dtype=torch.float32)

print("Number of test examples:", len(Y_test))


class EvalDataset(Dataset):
    def __init__(self, texts):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoded = tokenizer(
            self.texts[idx],
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
        }


loader = DataLoader(EvalDataset(texts), batch_size=BATCH_SIZE, shuffle=False)

# ==========================================
# 3. RUN BATCHED PREDICTIONS
# ==========================================
all_preds = []

with torch.no_grad():
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = torch.sigmoid(logits)
        preds = (probs >= threshold).float()
        all_preds.append(preds.cpu())

predictions = torch.cat(all_preds, dim=0)

# ==========================================
# 4. METRICS & CONFUSION MATRICES
# ==========================================
def evaluate_label(actual, predicted):
    tp = ((actual == 1) & (predicted == 1)).sum().item()
    tn = ((actual == 0) & (predicted == 0)).sum().item()
    fp = ((actual == 0) & (predicted == 1)).sum().item()
    fn = ((actual == 1) & (predicted == 0)).sum().item()

    total = len(actual)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
    }


def display_results(label, res):
    print(f"\n{label.upper()} RESULTS")
    print(f"  TP: {res['TP']} | TN: {res['TN']} | FP: {res['FP']} | FN: {res['FN']}")
    print(f"  Accuracy:  {res['Accuracy'] * 100:.2f}%")
    print(f"  Precision: {res['Precision'] * 100:.2f}%")
    print(f"  Recall:    {res['Recall'] * 100:.2f}%")
    print(f"  F1-score:  {res['F1-score']:.4f}")
    print("\n  Confusion Matrix:")
    print("                Predicted 0   Predicted 1")
    print(f"  Actual 0      {res['TN']:<13} {res['FP']}")
    print(f"  Actual 1      {res['FN']:<13} {res['TP']}")


dep_res = evaluate_label(Y_test[:, 0], predictions[:, 0])
anx_res = evaluate_label(Y_test[:, 1], predictions[:, 1])

display_results("Depression", dep_res)
display_results("Anxiety", anx_res)

exact_match = (predictions == Y_test).all(dim=1).float().mean().item()
print(f"\nEXACT-MATCH ACCURACY: {exact_match * 100:.2f}%")
print("\nMODEL EVALUATION COMPLETED!")
