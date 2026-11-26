
import torch
import torch.nn as nn

# Simulated model outputs
logits = torch.tensor([
    [2.0, -1.0],
    [-1.0, 2.0]
])

# Correct training labels
# Column 1 = Depression
# Column 2 = Anxiety
labels = torch.tensor([
    [1.0, 0.0],
    [0.0, 1.0]
])

# Create the loss function
loss_function = nn.BCEWithLogitsLoss()

# Calculate the loss
loss = loss_function(logits, labels)

print("MODEL OUTPUTS:")
print(logits)

print("\nCORRECT LABELS:")
print(labels)

print("\nTRAINING LOSS:")
print(loss.item())
