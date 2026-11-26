
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

# Load dataset
df = pd.read_csv("project_dataset.csv")

# Stop if no real records are available
if len(df) == 0:
    raise ValueError("Dataset is empty. Add verified research data first.")

# Select input and target columns
X = df["text"].astype(str)

y = df[["depression", "anxiety"]]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create the model pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=10000)),
    ("classifier", MultiOutputClassifier(
        LogisticRegression(max_iter=1000)
    ))
])

# Train the model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate
print("\nMODEL EVALUATION")

for index, label in enumerate(["Depression", "Anxiety"]):
    print(f"\n{label}")
    print(classification_report(
        y_test.iloc[:, index],
        predictions[:, index],
        zero_division=0
    ))
