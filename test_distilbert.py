
import torch
from transformers import AutoTokenizer, AutoModel

model_name = "distilbert/distilbert-base-uncased"

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Loading transformer model...")

model = AutoModel.from_pretrained(model_name)

print("\nMODEL LOADED SUCCESSFULLY")

print("Model type:", model.config.model_type)
print("Hidden size:", model.config.hidden_size)
print("Number of transformer layers:", model.config.n_layers)

# Test with a fictional, non-sensitive sentence
sample_text = "I feel worried about my upcoming examination."

tokens = tokenizer(
    sample_text,
    return_tensors="pt",
    truncation=True,
    max_length=128
)

print("\nTOKENIZED INPUT:")
print(tokens["input_ids"])

with torch.no_grad():
    output = model(**tokens)

print("\nOUTPUT SHAPE:")
print(output.last_hidden_state.shape)
