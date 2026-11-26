
import csv

# Open the training dataset
with open("train.csv", "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    # Convert the dataset into a list
    training_data = list(reader)

# Display the number of training examples
print("Number of training examples:", len(training_data))

# Display the first example
print("\nFirst training example:")
print(training_data[0])

# Create an empty vocabulary
vocabulary = {}

# Go through every training example
for example in training_data:

    # Get the sentence and convert it to lowercase
    sentence = example["text"].lower()

    # Separate the sentence into words
    words = sentence.split()

    # Give each new word a unique number
    for word in words:
        if word not in vocabulary:
            vocabulary[word] = len(vocabulary) + 1

# Display the vocabulary
print("\nVocabulary size:", len(vocabulary))

print("\nFirst 20 vocabulary words:")
for word, number in list(vocabulary.items())[:20]:
    print(word, ":", number)

# Convert one sentence into a numerical vector
def convert_to_vector(sentence):

    # Create a list of zeros
    vector = [0] * len(vocabulary)

    # Separate the sentence into words
    words = sentence.lower().split()

    # Count each word in the sentence
    for word in words:

        if word in vocabulary:

            # Find the word's position
            position = vocabulary[word] - 1

            # Increase its count
            vector[position] += 1

    return vector


# Test the function using our first sentence
first_sentence = training_data[0]["text"]

numerical_vector = convert_to_vector(first_sentence)

print("\nOriginal sentence:")
print(first_sentence)

print("\nNumerical vector:")
print(numerical_vector)

print("\nVector length:")
print(len(numerical_vector))

import torch

# Convert the numerical vector into a PyTorch tensor
input_tensor = torch.tensor(
    numerical_vector,
    dtype=torch.float32
)

# Display the tensor
print("\nPyTorch Tensor:")
print(input_tensor)

# Display its shape
print("\nTensor shape:")
print(input_tensor.shape)

# Display its data type
print("\nTensor data type:")
print(input_tensor.dtype)

# Prepare empty lists
X = []
Y = []

# Process all training examples
for example in training_data:

    # Convert the sentence into numbers
    vector = convert_to_vector(example["text"])

    # Store the numerical vector
    X.append(vector)

    # Store the two correct labels
    labels = [
        int(example["depression"]),
        int(example["anxiety"])
    ]

    Y.append(labels)


# Convert both lists into PyTorch tensors
X = torch.tensor(X, dtype=torch.float32)
Y = torch.tensor(Y, dtype=torch.float32)


# Display the results
print("\nINPUT DATA SHAPE:")
print(X.shape)

print("\nOUTPUT LABELS SHAPE:")
print(Y.shape)

print("\nFIRST EXAMPLE LABELS:")
print(Y[0])

import torch.nn as nn

# Build the neural network
class SimpleNeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        # First layer: 280 inputs to 32 neurons
        self.hidden = nn.Linear(280, 32)

        # Activation function
        self.relu = nn.ReLU()

        # Second layer: 32 neurons to 2 outputs
        self.output = nn.Linear(32, 2)

    def forward(self, x):

        # Pass data through the hidden layer
        x = self.hidden(x)

        # Apply ReLU
        x = self.relu(x)

        # Produce the final outputs
        x = self.output(x)

        return x


# Create the neural network
model = SimpleNeuralNetwork()

# Test the model with our training data
predictions = model(X)

print("\nNEURAL NETWORK:")
print(model)

print("\nPREDICTION SHAPE:")
print(predictions.shape)

print("\nFIRST PREDICTION:")
print(predictions[0])

# STEP 7: Calculate the initial loss

loss_function = nn.BCEWithLogitsLoss()

# Get predictions
predictions = model(X)

# Calculate the loss
loss = loss_function(predictions, Y)

print("\nINITIAL LOSS:")
print(loss.item())

# STEP 8: Create the optimizer

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

print("\nOPTIMIZER CREATED SUCCESSFULLY")

# STEP 9: Train the neural network

epochs = 100

for epoch in range(epochs):

    # Make predictions
    predictions = model(X)

    # Calculate loss
    loss = loss_function(predictions, Y)

    # Clear old gradients
    optimizer.zero_grad()

    # Calculate new gradients
    loss.backward()

    # Update model weights
    optimizer.step()

    # Display progress
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

print("\nTRAINING COMPLETED!")

# STEP 10: Evaluate using validation data

def load_split(file_name):
    with open(file_name, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        examples = list(reader)

    inputs = []
    labels = []

    for example in examples:
        vector = convert_to_vector(example["text"])
        inputs.append(vector)

        label = [
            int(example["depression"]),
            int(example["anxiety"])
        ]
        labels.append(label)

    inputs = torch.tensor(inputs, dtype=torch.float32)
    labels = torch.tensor(labels, dtype=torch.float32)

    return inputs, labels


# Load validation examples
X_validation, Y_validation = load_split("validation.csv")

# Evaluate the model
model.eval()

with torch.no_grad():
    validation_predictions = model(X_validation)

    validation_loss = loss_function(
        validation_predictions,
        Y_validation
    )

    probabilities = torch.sigmoid(validation_predictions)

    predicted_labels = (probabilities >= 0.5).float()

    accuracy = (
        (predicted_labels == Y_validation).float().mean(dim=0) * 100
    )

    exact_accuracy = (
        (predicted_labels == Y_validation)
        .all(dim=1)
        .float()
        .mean() * 100
    )

print("\nVALIDATION RESULTS")
print("Validation examples:", len(Y_validation))
print("Validation loss:", validation_loss.item())
print("Depression label accuracy:", accuracy[0].item(), "%")
print("Anxiety label accuracy:", accuracy[1].item(), "%")
print("Exact match accuracy:", exact_accuracy.item(), "%")

# STEP 11: Final test evaluation

X_test, Y_test = load_split("test.csv")

model.eval()

with torch.no_grad():
    test_predictions = model(X_test)

    test_loss = loss_function(test_predictions, Y_test)

    test_probabilities = torch.sigmoid(test_predictions)

    test_labels = (test_probabilities >= 0.5).float()

    test_accuracy = (
        (test_labels == Y_test).float().mean(dim=0) * 100
    )

    test_exact_accuracy = (
        (test_labels == Y_test)
        .all(dim=1)
        .float()
        .mean() * 100
    )

print("\nFINAL TEST RESULTS")
print("Test examples:", len(Y_test))
print("Test loss:", test_loss.item())
print("Depression accuracy:", test_accuracy[0].item(), "%")
print("Anxiety accuracy:", test_accuracy[1].item(), "%")
print("Exact match accuracy:", test_exact_accuracy.item(), "%")

# STEP 12: Save the trained neural network

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "vocabulary": vocabulary,
        "input_size": 280,
        "hidden_size": 32,
        "output_size": 2
    },
    "neural_network_from_scratch.pth"
)

print("\nMODEL SAVED SUCCESSFULLY!")
