import torch
import torch.nn as nn
import csv

# Make model initialization reproducible
torch.manual_seed(42)

# Load the training dataset
with open("train.csv", "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    training_data = list(reader)

print("Number of training examples:", len(training_data))

# Create special tokens
vocabulary = {
    "<PAD>": 0,
    "<UNK>": 1
}

# Build vocabulary from training sentences
for example in training_data:
    words = example["text"].lower().split()

    for word in words:
        if word not in vocabulary:
            vocabulary[word] = len(vocabulary)

print("\nVocabulary size:", len(vocabulary))

# Display the first 20 words
print("\nFirst 20 vocabulary entries:")

for word, number in list(vocabulary.items())[:20]:
    print(word, ":", number)

# Convert a sentence into token numbers
def tokenize_sentence(sentence):
    words = sentence.lower().split()

    token_ids = []

    for word in words:
        if word in vocabulary:
            token_ids.append(vocabulary[word])
        else:
            token_ids.append(vocabulary["<UNK>"])

    return token_ids


# Test the function
first_sentence = training_data[0]["text"]

token_numbers = tokenize_sentence(first_sentence)

print("\nORIGINAL SENTENCE:")
print(first_sentence)

print("\nTOKEN NUMBERS:")
print(token_numbers)

print("\nNUMBER OF TOKENS:")
print(len(token_numbers))

# Set the maximum sentence length
MAX_LENGTH = 32

# Convert sentences into equal-length sequences
def pad_sequence(token_ids):

    # Add padding if sentence is shorter
    if len(token_ids) < MAX_LENGTH:
        padding_length = MAX_LENGTH - len(token_ids)

        token_ids = token_ids + [vocabulary["<PAD>"]] * padding_length

    # Cut sentence if it is longer
    else:
        token_ids = token_ids[:MAX_LENGTH]

    return token_ids


# Test padding
padded_numbers = pad_sequence(token_numbers)

print("\nPADDED TOKEN NUMBERS:")
print(padded_numbers)

print("\nPADDED SEQUENCE LENGTH:")
print(len(padded_numbers))

# Set the maximum sentence length
MAX_LENGTH = 32

def pad_sequence(token_ids):

    if len(token_ids) < MAX_LENGTH:
        padding_length = MAX_LENGTH - len(token_ids)

        token_ids = token_ids + [vocabulary["<PAD>"]] * padding_length

    else:
        token_ids = token_ids[:MAX_LENGTH]

    return token_ids


# Test padding on the first sentence
padded_numbers = pad_sequence(token_numbers)

print("\nPADDED TOKEN NUMBERS:")
print(padded_numbers)

print("\nPADDED SEQUENCE LENGTH:")
print(len(padded_numbers))

# Prepare all training sentences

# Prepare all training sentences
X_sequences = []
Y_labels = []

for example in training_data:

    # Convert sentence into token numbers
    token_ids = tokenize_sentence(example["text"])

    # Add padding
    padded_ids = pad_sequence(token_ids)

    # Store the padded sentence
    X_sequences.append(padded_ids)

    # Get the two labels
    labels = [
        int(example["depression"]),
        int(example["anxiety"])
    ]

    Y_labels.append(labels)


# Convert sequences and labels into PyTorch tensors
X = torch.tensor(
    X_sequences,
    dtype=torch.long
)

Y = torch.tensor(
    Y_labels,
    dtype=torch.float32
)


print("\nTRANSFORMER INPUT SHAPE:")
print(X.shape)

print("\nTRANSFORMER OUTPUT LABEL SHAPE:")
print(Y.shape)

print("\nFIRST PADDED TRAINING SEQUENCE:")
print(X[0])


# Create an embedding layer
embedding_layer = nn.Embedding(
    num_embeddings=len(vocabulary),
    embedding_dim=16,
    padding_idx=0
)

# Convert all token sequences into embeddings
embedded_sequences = embedding_layer(X)

print("\nEMBEDDING RESULTS")
print("Original input shape:", X.shape)
print("Embedded input shape:", embedded_sequences.shape)

# Display the first token's embedding
print("\nFIRST TOKEN EMBEDDING:")
print(embedded_sequences[0][0])

# Set the maximum sequence length
max_length = 32

# Create positional embedding layer
position_embedding = nn.Embedding(
    num_embeddings=max_length,
    embedding_dim=16
)

# Create position numbers from 0 to 31
positions = torch.arange(max_length)

# Convert positions into embeddings
position_vectors = position_embedding(positions)

# Add positional information to token embeddings
transformer_input = embedded_sequences + position_vectors

print("\nPOSITIONAL EMBEDDING RESULTS")
print("Position embedding shape:", position_vectors.shape)
print("Transformer input shape:", transformer_input.shape)

print("\nFIRST TOKEN WITH POSITIONAL INFORMATION:")
print(transformer_input[0][0])

# Create a self-attention layer
self_attention = nn.MultiheadAttention(
    embed_dim=16,
    num_heads=2,
    batch_first=True
)

# Apply self-attention
attention_output, attention_weights = self_attention(
    transformer_input,
    transformer_input,
    transformer_input
)

print("\nSELF-ATTENTION RESULTS")
print("Input shape:", transformer_input.shape)
print("Attention output shape:", attention_output.shape)
print("Attention weights shape:", attention_weights.shape)

# Create a Transformer encoder layer
encoder_layer = nn.TransformerEncoderLayer(
    d_model=16,
    nhead=2,
    dim_feedforward=32,
    dropout=0.1,
    batch_first=True
)

# Create the Transformer encoder
transformer_encoder = nn.TransformerEncoder(
    encoder_layer,
    num_layers=1
)

# Apply the encoder
encoder_output = transformer_encoder(
    transformer_input
)

# MASKED MEAN POOLING

# Identify real tokens and ignore padding tokens
mask = (X != 0).unsqueeze(-1)

# Count the real tokens in each sentence
token_count = mask.sum(dim=1)

# Replace padding representations with zero
masked_output = encoder_output * mask

# Add the real token representations together
sum_of_tokens = masked_output.sum(dim=1)

# Calculate the average representation
pooled_output = sum_of_tokens / token_count.clamp(min=1)

print("\nPOOLING RESULTS")
print("Encoder output shape:", encoder_output.shape)
print("Pooled output shape:", pooled_output.shape)


print("\nTRANSFORMER ENCODER RESULTS")
print("Input shape:", transformer_input.shape)
print("Encoder output shape:", encoder_output.shape)
# CLASSIFICATION LAYER


# FINAL CLASSIFICATION LAYER

classification_layer = nn.Linear(16, 2)

classification_output = classification_layer(pooled_output)

print("\nFINAL CLASSIFICATION RESULTS")
print("Pooled output shape:", pooled_output.shape)
print("Classification output shape:", classification_output.shape)



print("\nCLASSIFICATION RESULTS")
print("Encoder output shape:", encoder_output.shape)
print("Classification output shape:", classification_output.shape)

# STEP 1: CREATE OUR TRANSFORMER MODEL

class SmallTransformer(nn.Module):

    def __init__(self, vocab_size, max_length=32):

        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=16,
            padding_idx=0
        )

        # Positional embedding layer
        self.position_embedding = nn.Embedding(
            num_embeddings=max_length,
            embedding_dim=16
        )

        # Transformer encoder layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=16,
            nhead=2,
            dim_feedforward=32,
            dropout=0.1,
            batch_first=True
        )

        # Complete transformer encoder
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=1
        )

        # Final classification layer
        self.classifier = nn.Linear(16, 2)

    def forward(self, input_ids):

        # Create token embeddings
        embedded = self.embedding(input_ids)

        # Create position numbers
        positions = torch.arange(
            input_ids.size(1),
            device=input_ids.device
        ).unsqueeze(0)

        # Add positional information
        position_vectors = self.position_embedding(positions)

        transformer_input = embedded + position_vectors

        # Identify padding tokens
        padding_mask = (input_ids == 0)

        # Process through Transformer Encoder
        encoder_output = self.transformer_encoder(
            transformer_input,
            src_key_padding_mask=padding_mask
        )

        # Create mask for real tokens
        mask = (input_ids != 0).unsqueeze(-1)

        # Count real tokens
        token_count = mask.sum(dim=1)

        # Ignore padding representations
        masked_output = encoder_output * mask

        # Combine token representations
        sum_of_tokens = masked_output.sum(dim=1)

        # Calculate sentence representation
        pooled_output = sum_of_tokens / token_count.clamp(min=1)

        # Produce two classification scores
        output = self.classifier(pooled_output)

        return output

# CREATE THE TRANSFORMER MODEL

model = SmallTransformer(
    vocab_size=len(vocabulary),
    max_length=32
)

# TEST THE MODEL
model_output = model(X)

print("\nCOMPLETE TRANSFORMER MODEL")
print("Input shape:", X.shape)
print("Output shape:", model_output.shape)

# STEP 7: DEFINE THE LOSS FUNCTION

# STEP 6: PREPARE VALIDATION AND TEST DATA

def load_dataset(filename):

    with open(filename, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        dataset = list(reader)

    sequences = []
    labels = []

    for example in dataset:

        token_ids = tokenize_sentence(example["text"])
        padded_ids = pad_sequence(token_ids)

        sequences.append(padded_ids)

        labels.append([
            float(example["depression"]),
            float(example["anxiety"])
        ])

    X_data = torch.tensor(sequences, dtype=torch.long)
    Y_data = torch.tensor(labels, dtype=torch.float32)
    Y = torch.tensor(
    Y_labels,
    dtype=torch.float32
)

    return X_data, Y_data



X_val, Y_val = load_dataset("validation.csv")
X_test, Y_test = load_dataset("test.csv")

print("\nVALIDATION INPUT:", X_val.shape)
print("VALIDATION LABELS:", Y_val.shape)

print("\nTEST INPUT:", X_test.shape)
print("TEST LABELS:", Y_test.shape)


# STEP 7: DEFINE THE LOSS FUNCTION

loss_function = nn.BCEWithLogitsLoss()

print("\nLOSS FUNCTION")
print("Binary Cross Entropy with Logits Loss")


# STEP 8: DEFINE THE OPTIMIZER

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("\nOPTIMIZER")
print("Adam Optimizer")
print("Learning rate: 0.001")


# STEP 9: TRAIN THE TRANSFORMER MODEL

epochs = 50

print("\nSTARTING TRANSFORMER TRAINING")

# Track the best validation performance
best_validation_loss = float("inf")

# Store the best model parameters
best_model_state = None

for epoch in range(epochs):

    # Put the model in training mode
    model.train()

    # Clear previous gradients
    optimizer.zero_grad()

    # Make predictions
    predictions = model(X)

    # Calculate training loss
    loss = loss_function(predictions, Y)

    # Calculate gradients
    loss.backward()

    # Update model parameters
    optimizer.step()

    # Evaluate using validation data
    
    # Evaluate using validation data
    model.eval()

    with torch.no_grad():

        validation_predictions = model(X_val)

        validation_loss = loss_function(
            validation_predictions,
            Y_val
        )

    # Check whether validation performance improved
    if validation_loss.item() < best_validation_loss:

        best_validation_loss = validation_loss.item()

        # Save a copy of the best model parameters
        best_model_state = {
            name: parameter.detach().clone()
            for name, parameter in model.state_dict().items()
        }

        print("New best model saved!")

    # Display progress every 10 epochs
    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Training Loss: {loss.item():.4f}, "
            f"Validation Loss: {validation_loss.item():.4f}"
        )


print("\nTRANSFORMER TRAINING COMPLETED")

# Restore the model with the lowest validation loss
model.load_state_dict(best_model_state)

print("Best model restored successfully!")
print("Best validation loss:", round(best_validation_loss, 4))



# STEP 10: EVALUATE THE TRANSFORMER MODEL

model.eval()

with torch.no_grad():

    # Make predictions on test data
    test_logits = model(X_test)

    # Convert logits into probabilities
    test_probabilities = torch.sigmoid(test_logits)

    # Convert probabilities into binary predictions
    test_predictions = (test_probabilities >= 0.5).float()


# Calculate accuracy for each label
depression_correct = (
    test_predictions[:, 0] == Y_test[:, 0]
).sum().item()

anxiety_correct = (
    test_predictions[:, 1] == Y_test[:, 1]
).sum().item()

depression_accuracy = depression_correct / len(Y_test) * 100
anxiety_accuracy = anxiety_correct / len(Y_test) * 100

# Calculate exact-match accuracy
exact_matches = (
    (test_predictions == Y_test).all(dim=1)
).sum().item()

exact_match_accuracy = exact_matches / len(Y_test) * 100


print("\nTRANSFORMER TEST RESULTS")

print("Depression accuracy:", round(depression_accuracy, 2), "%")
print("Anxiety accuracy:", round(anxiety_accuracy, 2), "%")
print("Exact-match accuracy:", round(exact_match_accuracy, 2), "%")

print("\nACTUAL LABELS:")
print(Y_test)

print("\nPREDICTED LABELS:")
print(test_predictions)

print("\nPREDICTED PROBABILITIES:")
print(test_probabilities)


# STEP 11: SAVE THE TRAINED TRANSFORMER

model.eval()

checkpoint = {
    "model_state_dict": model.state_dict(),
    "vocabulary": vocabulary,
    "max_length": MAX_LENGTH,
    "embedding_dim": 16,
    "num_heads": 2,
    "feedforward_dim": 32,
    "num_layers": 1,
    "labels": ["depression", "anxiety"],
    "threshold": 0.5
}

torch.save(
    checkpoint,
    "small_transformer_model.pth"
)

print("\nTRANSFORMER MODEL SAVED SUCCESSFULLY!")
print("File: small_transformer_model.pth")
