from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

texts = [
    "I enjoy playing football",
    "The team won the match",
    "Players practise before the game",
    "Basketball is my favourite sport",
    "We watched a tennis game",
    "The athlete trained for the race",
    "The coach planned the next match",
    "Fans cheered for their team",
    "He kicked the ball into the goal",
    "The runners crossed the finish line",

    "I baked bread in the kitchen",
    "The soup needs more salt",
    "I cooked rice for dinner",
    "Fresh fruit makes a tasty snack",
    "The cake is in the oven",
    "She prepared vegetable stew",
    "The chef cooked delicious pasta",
    "We bought fresh oranges",
    "The potatoes are ready to boil",
    "I prepared jollof rice for lunch"
]

labels = [
    "sports", "sports", "sports", "sports", "sports",
    "sports", "sports", "sports", "sports", "sports",

    "food", "food", "food", "food", "food",
    "food", "food", "food", "food", "food"
]


# Split our examples into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.4,
    random_state=42,
    stratify=labels
)

# Convert text into numerical features
vectorizer = TfidfVectorizer()
X_train_numbers = vectorizer.fit_transform(X_train)
X_test_numbers = vectorizer.transform(X_test)

# Create and train our model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_numbers, y_train)

# Make predictions using the testing data
predictions = model.predict(X_test_numbers)

# Make predictions using the training data
train_predictions = model.predict(X_train_numbers)

# Calculate training accuracy
train_accuracy = accuracy_score(y_train, train_predictions)

# Calculate testing accuracy
test_accuracy = accuracy_score(y_test, predictions)

# Display results
print("\nTRAINING VS TESTING ACCURACY")
print("Training accuracy:", round(train_accuracy * 100, 2), "%")
print("Testing accuracy:", round(test_accuracy * 100, 2), "%")

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

print("MODEL EVALUATION")
print("----------------")

for sentence, actual, predicted in zip(X_test, y_test, predictions):

    print("Sentence:", sentence)
    print("Actual:", actual)
    print("Predicted:", predicted)

    if actual == predicted:
        print("Result: Correct")
    else:
        print("Result: Incorrect")

    print("----------------")

print("Model accuracy:", round(accuracy * 100, 2), "%")
# Create the confusion matrix
matrix = confusion_matrix(
    y_test,
    predictions,
    labels=["food", "sports"]
)

print("\nCONFUSION MATRIX")
print(matrix)
# Display precision, recall and F1-score
print("\nCLASSIFICATION REPORT")

report = classification_report(
    y_test,
    predictions,
    labels=["food", "sports"],
    target_names=["food", "sports"],
    zero_division=0
)

print(report)

# Create a complete machine-learning pipeline
cv_model = make_pipeline(
    TfidfVectorizer(),
    LogisticRegression(max_iter=1000)
)

# Create five-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Evaluate the model across five folds
cv_scores = cross_val_score(
    cv_model,
    texts,
    labels,
    cv=cv,
    scoring="accuracy"
)

# Display the results
print("\nCROSS-VALIDATION RESULTS")

for fold, score in enumerate(cv_scores, start=1):
    print(f"Fold {fold}: {score * 100:.2f}%")

print(
    "Average accuracy:",
    round(cv_scores.mean() * 100, 2),
    "%"
)
