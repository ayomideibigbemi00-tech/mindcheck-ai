import streamlit as st
from transformers import pipeline

# Page settings
st.set_page_config(
    page_title="Emotional Text Signal Analyzer",
    page_icon="🧠",
    layout="centered"
)

# Load the AI model
@st.cache_resource
def load_model():
    return pipeline(
        "text-classification",
        model="bhadresh-savani/bert-base-uncased-emotion"
    )

classifier = load_model()

# Application introduction
st.title("🧠 Emotional Text Signal Analyzer")

st.write(
    "An AI-powered tool that explores emotional "
    "patterns in written text."
)

st.divider()

# Text input section
st.subheader("Enter your text")

user_text = st.text_area(
    "Paste your text below:",
    height=150,
    placeholder="Write something here..."
)

# Analysis section
if st.button("Analyze text", use_container_width=True):

    if user_text.strip():

        prediction = classifier(user_text)
        all_predictions = classifier(user_text, top_k=None)

        result = prediction[0]

        emotion = result["label"]
        score = result["score"] * 100

        st.divider()

        st.subheader("Analysis results")

        st.success(f"Predicted emotion: {emotion.title()}")

        st.metric(
            "Model confidence score",
            f"{score:.2f}%"
        )

        st.subheader("All emotion scores")

        for item in all_predictions:

            emotion_name = item["label"]
            emotion_score = item["score"] * 100

            st.write(emotion_name.title())
            st.progress(emotion_score / 100)
            st.caption(f"{emotion_score:.2f}%")

        st.subheader("Your submitted text")
        st.write(user_text)

    else:
        st.warning("Please enter some text first.")

# Safety information
st.divider()

st.caption(
    "This application demonstrates automated emotion "
    "classification. It does not diagnose depression, "
    "anxiety, or any other mental-health condition."
)