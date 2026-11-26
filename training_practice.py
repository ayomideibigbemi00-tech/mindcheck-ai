
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# 1. Prepare our training examples
texts = [
    "I enjoy playing football",
    "The team won the match",
    "Players practise before the game",
    "Basketball is my favourite sport",
    "We watched a tennis game",
    "I baked bread in the kitchen",
    "The soup needs more salt",
    "I cooked rice for dinner",
    "Fresh fruit makes a tasty snack",
    "The cake is in the oven"
]

# 2. Prepare the correct labels
labels = [
    "sports",
    "sports",
    "sports",
    "sports",
    "sports",
    "food",
    "food",
    "food",
    "food",
    "food"
]

# 3. Convert the text into numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

# 4. Create our machine-learning model
model = LogisticRegression(max_iter=1000)

# 5. Train the model
model.fit(X, labels)

# 6. Give the model a new sentence
new_text = "The players enjoyed their football match"

# 7. Convert the new sentence into numbers
new_text_numbers = vectorizer.transform([new_text])

# 8. Ask the model to make a prediction
prediction = model.predict(new_text_numbers)

print("New sentence:", new_text)
print("Predicted category:", prediction[0])
