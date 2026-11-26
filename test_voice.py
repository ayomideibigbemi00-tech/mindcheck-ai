from vosk import Model, KaldiRecognizer

# Location of our downloaded speech model
MODEL_PATH = "vosk-model-small-en-us-0.15/vosk-model-small-en-us-0.15"

print("Loading speech recognition model...")

# Load the model
model = Model(MODEL_PATH)

# Create a speech recognizer
recognizer = KaldiRecognizer(model, 16000)

print("Vosk model loaded successfully!")
print("Speech recognizer is ready.")