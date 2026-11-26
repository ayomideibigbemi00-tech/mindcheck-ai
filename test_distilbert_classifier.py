import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# Choose the DistilBERT model
model_name = "distilbert/distilbert-base-uncased"

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Configure the model for two independent labels
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
    problem_type="multi_label_classification"
)

# Create a sample sentence
sample_text = "I feel worried about my upcoming examination."

# Convert the sentence into tokens
inputs = tokenizer(
    sample_text,
    return_tensors="pt",
    truncation=True,
    max_length=128
)

# Pass the tokens through the model
with torch.no_grad():
    outputs = model(**inputs)

# Display the model output
print("MODEL:", model.config.model_type)
print("NUMBER OF LABELS:", model.config.num_labels)
print("OUTPUT SHAPE:", outputs.logits.shape)
print("RAW OUTPUT:", outputs.logits)