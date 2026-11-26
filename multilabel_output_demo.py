
import torch

# Simulated model outputs (not real predictions)
logits = torch.tensor([
    [2.0, -1.0],
    [-1.0, 2.0],
    [2.0, 2.0],
    [-1.0, -1.0]
])

# Convert logits into probabilities
probabilities = torch.sigmoid(logits)

# Apply a demonstration threshold
predictions = (probabilities >= 0.5).int()

labels = ["Depression", "Anxiety"]

for i in range(len(predictions)):
    print(f"\nExample {i + 1}")

    for j in range(2):
        print(
            labels[j],
            "Probability:",
            round(probabilities[i][j].item() * 100, 2),
            "%",
            "Predicted label:",
            predictions[i][j].item()
        )
