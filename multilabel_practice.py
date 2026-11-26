
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression

# Our practice sentences
texts = [
    "We learned Python in computer class",
    "The teacher showed us how to write code",
    "Students practised coding during the lesson",
    "The class built a computer program",

    "I wrote a Python script to rename files",
    "Debugging code took me an hour",
    "The software uses a loop to repeat tasks",
    "My program sorts a list of numbers",

    "The teacher explained fractions in class",
    "We studied history today",
    "Students completed their geography homework",
    "The science class discussed plants",

    "My phone battery needs charging",
    "The weather is sunny this morning",
    "The bus arrived late at the station",
    "My favourite meal is jollof rice"
]

# Two independent labels:
# First column = coding
# Second column = education

labels = [
    [1, 1], [1, 1], [1, 1], [1, 1],
    [1, 0], [1, 0], [1, 0], [1, 0],
    [0, 1], [0, 1], [0, 1], [0, 1],
    [0, 0], [0, 0], [0, 0], [0, 0]
]

# Convert the sentences into numbers
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

# Create the multi-output model
model = MultiOutputClassifier(
    LogisticRegression(max_iter=1000)
)

# Train the model
model.fit(X, labels)

# Test with a new sentence
new_text = "Our teacher taught us Python coding in class"

new_text_numbers = vectorizer.transform([new_text])

prediction = model.predict(new_text_numbers)

print("New sentence:", new_text)
print("Predicted labels:", prediction[0])

print("Coding:", prediction[0][0])
print("Education:", prediction[0][1])
