from pathlib import Path
import re
import numpy as np
import pandas as pd

# ==========================================
# 1. CONFIGURATION
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
KAGGLE_PATH = BASE_DIR / "Combined Data.csv"
EXTRA_NEGATIVES_PATH = BASE_DIR / "Mental_Health_6Class_Final_Cleaned.csv"
OUTPUT_PATH = BASE_DIR / "project_dataset.csv"

MIN_WORDS = 20
MAX_WORDS = 120

# Balanced targets so pos_weight stays gentle (prevents false positives)
TARGET_DEPRESSION = 2500
TARGET_ANXIETY = 1500
TARGET_MIXED = 400
TARGET_NORMAL_KAGGLE = 2000
TARGET_HARD_NEGATIVES = 1000  # Everyday anger/sadness labeled (0, 0)

SEED = 42
rng = np.random.default_rng(SEED)


def first_sentences(text: str, max_words: int = 45) -> str:
    """Take the opening 1-2 sentences up to max_words for clean mixed pairing."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    selected = []
    word_total = 0
    for s in sentences:
        w = len(s.split())
        if w == 0:
            continue
        if word_total + w > max_words and selected:
            break
        selected.append(s)
        word_total += w
    result = " ".join(selected).strip()
    if not result:
        result = " ".join(text.split()[:max_words])
    if result[-1] not in ".!?":
        result += "."
    return result


# ==========================================
# 2. LOAD & CLEAN KAGGLE DATASET
# ==========================================
df = pd.read_csv(KAGGLE_PATH)
df = df.rename(columns={"statement": "text", "status": "label"})
df = df.dropna(subset=["text", "label"]).copy()

df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"] != ""]
df = df.drop_duplicates(subset=["text"])

df = df[df["label"].isin(["Normal", "Depression", "Anxiety"])].copy()
df["word_len"] = df["text"].str.split().str.len()
df = df[(df["word_len"] >= MIN_WORDS) & (df["word_len"] <= MAX_WORDS)].copy()

dep_pool = df[df["label"] == "Depression"].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
anx_pool = df[df["label"] == "Anxiety"].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
norm_pool = df[df["label"] == "Normal"].sample(frac=1.0, random_state=SEED).reset_index(drop=True)

# ==========================================
# 3. BUILD MIXED (1, 1) EXAMPLES (ZERO LEAKAGE)
# ==========================================
# Reserve rows exclusively for mixed pairing so they never appear in single-label rows
n_mixed = min(TARGET_MIXED, len(dep_pool) // 4, len(anx_pool) // 4)
dep_for_mix = dep_pool.iloc[:n_mixed]
anx_for_mix = anx_pool.iloc[:n_mixed]

dep_single = dep_pool.iloc[n_mixed : n_mixed + TARGET_DEPRESSION]
anx_single = anx_pool.iloc[n_mixed : n_mixed + TARGET_ANXIETY]
norm_single = norm_pool.iloc[:TARGET_NORMAL_KAGGLE]

mixed_rows = []
for i in range(n_mixed):
    d_part = first_sentences(dep_for_mix.iloc[i]["text"], max_words=45)
    a_part = first_sentences(anx_for_mix.iloc[i]["text"], max_words=45)
    combined = f"{d_part} {a_part}" if i % 2 == 0 else f"{a_part} {d_part}"
    mixed_rows.append({
        "text": combined,
        "depression": 1,
        "anxiety": 1,
        "source": "mixed_pair",
    })

mixed_df = pd.DataFrame(mixed_rows)

# ==========================================
# 4. ADD HARD NEGATIVES (EVERYDAY ANGER / SADNESS)
# ==========================================
hard_neg_df = pd.DataFrame(columns=["text", "depression", "anxiety", "source"])
if EXTRA_NEGATIVES_PATH.exists():
    extra = pd.read_csv(EXTRA_NEGATIVES_PATH)
    extra = extra.dropna(subset=["Text", "Emotion"]).copy()
    extra["text"] = extra["Text"].astype(str).str.strip()
    extra = extra[extra["Emotion"].isin(["Anger", "Sadness"])].copy()
    extra["word_len"] = extra["text"].str.split().str.len()
    extra = extra[(extra["word_len"] >= MIN_WORDS) & (extra["word_len"] <= MAX_WORDS)].copy()
    extra = extra.drop_duplicates(subset=["text"])

    n_hard = min(TARGET_HARD_NEGATIVES, len(extra))
    extra_sample = extra.sample(n=n_hard, random_state=SEED)
    hard_neg_df = pd.DataFrame({
        "text": extra_sample["text"].values,
        "depression": 0,
        "anxiety": 0,
        "source": "hard_negative_emotion",
    })
    print(f"Added {len(hard_neg_df)} everyday frustration/sadness hard negatives.")
else:
    print(f"Note: {EXTRA_NEGATIVES_PATH.name} not found; skipping hard negatives.")

# ==========================================
# 5. COMBINE, AUDIT & SAVE
# ==========================================
parts = [
    pd.DataFrame({"text": dep_single["text"].values, "depression": 1, "anxiety": 0, "source": "kaggle_depression"}),
    pd.DataFrame({"text": anx_single["text"].values, "depression": 0, "anxiety": 1, "source": "kaggle_anxiety"}),
    pd.DataFrame({"text": norm_single["text"].values, "depression": 0, "anxiety": 0, "source": "kaggle_normal"}),
    mixed_df,
    hard_neg_df,
]

final_df = pd.concat(parts, ignore_index=True)
final_df = final_df.drop_duplicates(subset=["text"])
final_df = final_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

final_df.to_csv(OUTPUT_PATH, index=False)

final_df["combo"] = final_df["depression"].astype(str) + "_" + final_df["anxiety"].astype(str)
final_df["word_len"] = final_df["text"].str.split().str.len()

print(f"\nSaved {len(final_df)} clean records to {OUTPUT_PATH.name}")
print("\nLabel combination counts (dep_anx):")
print(final_df["combo"].value_counts())
print("\nLength-Bias Check by combo:")
print(final_df.groupby("combo")["word_len"].agg(["count", "median", "mean"]).round(1))
