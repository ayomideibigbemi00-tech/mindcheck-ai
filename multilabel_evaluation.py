
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, hamming_loss, classification_report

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

labels = [
    [1, 1], [1, 1], [1, 1], [1, 1],
    [1, 0], [1, 0], [1, 0], [1, 0],
    [0, 1], [0, 1], [0, 1], [0, 1],
    [0, 0], [0, 0], [0, 0], [0, 0]
]

# Divide the dataset
X_train, X_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.25,
    random_state=42
)

# Create a complete machine-learning pipeline
model = make_pipeline(
    TfidfVectorizer(),
    MultiOutputClassifier(
        LogisticRegression(max_iter=1000)
    )
)

# Train the model
model.fit(X_train, y_train)

# Predict the test examples
predictions = model.predict(X_test)
# Measure vocabulary coverage
text_vectorizer = model.named_steps["tfidfvectorizer"]

test_vectors = text_vectorizer.transform(X_test)

print("\nVOCABULARY COVERAGE")

for sentence, vector in zip(X_test, test_vectors):

    print("\nSentence:", sentence)
    print("Available features:", vector.nnz)
    print("Total vocabulary size:", vector.shape[1])






# Evaluate the 
# Inspect the vocabulary learned during training
text_vectorizer = model.named_steps["tfidfvectorizer"]

analyze = text_vectorizer.build_analyzer()

print("\nVOCABULARY ANALYSIS")

for sentence in X_test:

    words = analyze(sentence)

    known_words = [
        word for word in words
        if word in text_vectorizer.vocabulary_
    ]

    unseen_words = [
        word for word in words
        if word not in text_vectorizer.vocabulary_
    ]

    print("\nSentence:", sentence)
    print("Known words:", known_words)
    print("Unseen words:", unseen_words)
    print("Known word count:", len(known_words))
    print("Unseen word count:", len(unseen_words))
model
accuracy = accuracy_score(y_test, predictions)
loss = hamming_loss(y_test, predictions)

print("MULTI-LABEL EVALUATION")
print("----------------------")

print("Actual labels:", y_test)
print("Predicted labels:", predictions)

print("\nExact-match accuracy:", round(accuracy * 100, 2), "%")
print("Hamming loss:", round(loss, 3))

print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_test,
    predictions,
    target_names=["Coding", "Education"],
    zero_division=0
))
# Examine each prediction
print("\nPREDICTION ERROR ANALYSIS")

for sentence, actual, predicted in zip(
    X_test, y_test, predictions
):
    print("\nSentence:", sentence)
    print("Actual labels:", actual)
    print("Predicted labels:", predicted)

    if all(actual == predicted):
        print("Result: Completely correct")
    else:
        print("Result: At least one incorrect label")