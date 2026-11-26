
import streamlit as st
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# 1. PAGE CONFIGURATION

st.set_page_config(
    page_title="Mental Health Text Research Prototype",
    page_icon="🧠",
    layout="centered"
)


# 2. MODEL LOCATION

PROJECT_FOLDER = Path(__file__).resolve().parent

MODEL_FOLDER = PROJECT_FOLDER / "trained_synthetic_distilbert"

device = torch.device("cpu")


# 3. LOAD THE TRAINED MODEL

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_FOLDER)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_FOLDER
    )

    model.to(device)
    model.eval()

    return tokenizer, model


# 4. APPLICATION TITLE

st.title("🧠 Mental Health Text Research Prototype")

st.write(
    "An experimental text-classification application "
    "using a fine-tuned DistilBERT model."
)


# 5. IMPORTANT DISCLAIMER

st.warning(
    "This application is for educational and research purposes only. "
    "It does not diagnose depression or anxiety, provide medical advice, "
    "or determine anyone's mental health condition. "
    "Its model was trained using a small synthetic dataset."
)


# 6. TEXT INPUT

st.subheader("Enter a text sample")

user_text = st.text_area(
    "Type or paste a fictional or non-sensitive text sample below:",
    height=150,
    placeholder="Enter your sample text here..."
)


# 7. CLASSIFICATION FUNCTION

def classify_text(text, tokenizer, model):

    encoding = tokenizer(
        text,
        max_length=96,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    with torch.inference_mode():

        outputs = model(
            input_ids=encoding["input_ids"].to(device),
            attention_mask=encoding["attention_mask"].to(device)
        )

        scores = torch.sigmoid(outputs.logits)[0]

    return scores.tolist()


# 8. PREDICTION BUTTON

if st.button("Analyse Text"):

    if not user_text.strip():

        st.error("Please enter some text first.")

    else:

        with st.spinner("Processing text..."):

            try:

                tokenizer, model = load_model()

                scores = classify_text(
                    user_text.strip(),
                    tokenizer,
                    model
                )

                depression_score = scores[0]
                anxiety_score = scores[1]

                st.subheader("Classification Results")

                # Depression result

                st.write("Depression-related language pattern")

                st.progress(float(depression_score))

                st.write(
    f"Experimental model output score: {depression_score * 100:.2f}%"
)

                if depression_score >= 0.5:
                    st.info(
    "The model score is above the experimental classification threshold."
)
                # Anxiety result

                st.write("Anxiety-related language pattern")

                st.progress(float(anxiety_score))

                st.write(
    f"Experimental model output score: {anxiety_score * 100:.2f}%"
)


                if anxiety_score >= 0.5:
                    st.info(
    "The model score is above the experimental classification threshold."
)
                st.caption(
                    "These scores represent the model's outputs, "
                    "not the probability that a person has a "
                    "mental health condition."
                )

            except Exception as error:

                st.error(
                    f"An error occurred while processing the text: {error}"
                )


# 9. PROJECT INFORMATION

with st.expander("About this project"):

    st.write(
        "This project explores the use of transformer-based "
        "natural language processing for classifying fictional "
        "text according to two independently assigned labels."
    )

    st.write(
        "The model is based on DistilBERT and was fine-tuned "
        "using 100 AI-assisted synthetic examples."
    )

    st.write(
        "The dataset and model have not been clinically validated."
    )
