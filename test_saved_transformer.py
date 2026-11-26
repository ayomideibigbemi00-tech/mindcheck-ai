
import torch
import torch.nn as nn


# Recreate the same Transformer architecture
class SmallTransformer(nn.Module):

    def __init__(self, vocab_size, max_length=32):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, 16, padding_idx=0
        )

        self.position_embedding = nn.Embedding(
            max_length, 16
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=16,
            nhead=2,
            dim_feedforward=32,
            dropout=0.1,
            batch_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=1
        )

        self.classifier = nn.Linear(16, 2)

    def forward(self, input_ids):

        embedded = self.embedding(input_ids)

        positions = torch.arange(
            input_ids.size(1),
            device=input_ids.device
        ).unsqueeze(0)

        transformer_input = (
            embedded + self.position_embedding(positions)
        )

        padding_mask = input_ids == 0

        encoder_output = self.transformer_encoder(
            transformer_input,
            src_key_padding_mask=padding_mask
        )

        mask = (input_ids != 0).unsqueeze(-1)

        masked_output = encoder_output * mask

        token_count = mask.sum(dim=1)

        pooled_output = (
            masked_output.sum(dim=1)
            / token_count.clamp(min=1)
        )

        return self.classifier(pooled_output)


# Load the saved checkpoint
checkpoint = torch.load(
    "small_transformer_model.pth",
    map_location="cpu",
    weights_only=True
)

# Recreate the model
vocabulary = checkpoint["vocabulary"]
max_length = checkpoint["max_length"]

model = SmallTransformer(
    vocab_size=len(vocabulary),
    max_length=max_length
)

# Load the trained parameters
model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("SAVED TRANSFORMER LOADED SUCCESSFULLY!")
print("Vocabulary size:", len(vocabulary))


# Test with a fictional sentence
sentence = "I enjoyed learning something new today."

words = sentence.lower().split()

token_ids = [
    vocabulary.get(word, vocabulary["<UNK>"])
    for word in words
]

token_ids = token_ids[:max_length]

token_ids += [vocabulary["<PAD>"]] * (
    max_length - len(token_ids)
)

input_tensor = torch.tensor(
    [token_ids],
    dtype=torch.long
)

# Make a prediction
with torch.no_grad():

    logits = model(input_tensor)

    probabilities = torch.sigmoid(logits)

print("\nINPUT SENTENCE:")
print(sentence)

print("\nMODEL OUTPUT:")
print(probabilities)

print("\nPREDICTION SCORES:")
print("Depression:", round(probabilities[0, 0].item(), 4))
print("Anxiety:", round(probabilities[0, 1].item(), 4))
