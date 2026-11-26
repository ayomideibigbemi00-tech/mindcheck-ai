
import streamlit as st
import torch
import torch.nn as nn
from pathlib import Path

# Page settings
st.set_page_config(
    page_title="Mental Health Text Research Prototype",
    page_icon="🧠",
    layout="centered"
)

# Recreate our neural network architecture
class SimpleNeuralNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()

        self.hidden = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.output = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.hidden(x)
        x = self.relu(x)
        x = self.output(x)
        return x


# Load our own trained model
@st.cache_resource
def load_model():
    model_path = Path("neural_network_from_scratch.pth")

    if not model_path.exists():
        raise FileNotFoundError("Trained model file not found.")

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    vocabulary = checkpoint["vocabulary"]

    model = SimpleNeuralNetwork(
        checkpoint["input_size"],
        checkpoint["hidden_size"],
        checkpoint["output_size"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, vocabulary


# Application heading
st.title("🧠 Mental Health Text Research Prototype")

st.write(
    "An educational project exploring how a neural network "
    "can identify depression-related and anxiety-related "
    "language patterns in text."
)

st.info(
    "Research demonstration only. This experimental model "
    "does not diagnose mental health conditions or replace "
    "professional support. It was trained using a small "
    "fictional dataset."
)

# Text input
st.subheader("Text Analysis")

user_text = st.text_area(
    "Enter a fictional sample sentence:",
    placeholder="Example: I have been worrying about my examinations lately.",
    height=150
)

# Analyse button
if st.button("Analyse Text"):

    if not user_text.strip():
        st.warning("Please enter some text first.")

    else:
        try:
            model, vocabulary = load_model()

            # Convert text into a Bag-of-Words vector
            words = user_text.lower().split()

            vector = [0.0] * len(vocabulary)

            for word in words:
                if word in vocabulary:
                    word_id = vocabulary[word]

                    if word_id > 0:
                        vector[word_id - 1] += 1

            # Convert vector to a PyTorch tensor
            input_tensor = torch.tensor(
                [vector],
                dtype=torch.float32
            )

            # Get model outputs
            with torch.no_grad():
                logits = model(input_tensor)
                scores = torch.sigmoid(logits)[0]

            depression_score = scores[0].item()
            anxiety_score = scores[1].item()

            st.subheader("Experimental Model Results")

            st.write("Depression-related language score")
            st.progress(depression_score)
            st.write(f"{depression_score * 100:.2f}%")

            st.write("Anxiety-related language score")
            st.progress(anxiety_score)
            st.write(f"{anxiety_score * 100:.2f}%")

            st.caption(
                "These are experimental model scores, not "
                "probabilities of having a mental health condition."
            )

        except Exception as error:
            st.error(f"Could not load or run the model: {error}")
