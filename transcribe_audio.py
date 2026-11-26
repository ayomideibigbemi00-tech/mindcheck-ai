import streamlit as st
import wave
import io
import json

from vosk import Model, KaldiRecognizer

MODEL_PATH = (
    "vosk-model-en-us-0.22-lgraph/"
    "vosk-model-en-us-0.22-lgraph"
)

st.set_page_config(page_title="Voice Recognition Test")

st.title("Local Speech Recognition Test")
st.write("Record a short message and convert it into text.")

@st.cache_resource
def load_model():
    return Model(MODEL_PATH)


model = load_model()

audio_file = st.audio_input(
    "Record your voice message",
    sample_rate=16000
)

if audio_file is not None:

    st.audio(audio_file)

    if st.button("Transcribe Voice"):

        audio_bytes = audio_file.getvalue()

        with wave.open(io.BytesIO(audio_bytes), "rb") as audio:

            channels = audio.getnchannels()
            sample_width = audio.getsampwidth()
            sample_rate = audio.getframerate()

            if channels != 1 or sample_width != 2:
                st.error("Audio must be mono, 16-bit WAV.")
                st.stop()

            recognizer = KaldiRecognizer(
                model,
                sample_rate
            )

            audio_data = audio.readframes(
                audio.getnframes()
            )

            recognizer.AcceptWaveform(audio_data)

            result = json.loads(recognizer.FinalResult())

            transcription = result.get("text", "")

            if transcription:
                st.success("Transcription successful!")
                st.write("Recognised text:")
                st.write(transcription)
            else:
                st.warning(
                    "No speech was recognised. "
                    "Please try recording again."
                )