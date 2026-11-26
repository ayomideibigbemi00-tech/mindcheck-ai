from transformers import AutoTokenizer

# Choose the same model we used earlier
model_name = "bhadresh-savani/bert-base-uncased-emotion"

# Load the model's tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Our example sentence
text = "I am not happy because I failed my exam."

# Break the sentence into tokens
tokens = tokenizer.tokenize(text)

# Convert the text into numerical IDs
token_ids = tokenizer(text)

# Display the results
print("Original text:", text)
print("Tokens:", tokens)
print("Input IDs:", token_ids["input_ids"])
tokens_with_ids = tokenizer.convert_ids_to_tokens(token_ids["input_ids"])

print("Tokens with special markers:", tokens_with_ids)
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="bhadresh-savani/bert-base-uncased-emotion"
)

text = "I failed my exam and I feel disappointed."

prediction = classifier(text, top_k=None)

print("All predictions:", prediction)
