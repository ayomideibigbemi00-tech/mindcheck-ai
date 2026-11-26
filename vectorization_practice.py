
from sklearn.feature_extraction.text import CountVectorizer

# Our practice sentences
sentences = [
    "I enjoy playing football",
    "The team won the match",
    "I baked bread in the kitchen",
    "The bread was fresh"
]

# Create our vectorizer
vectorizer = CountVectorizer()

# Convert sentences into numbers
number_matrix = vectorizer.fit_transform(sentences)

# Display the words the computer learned
print("Vocabulary:")
print(vectorizer.get_feature_names_out())

# Display the numerical representations
print("\nNumerical representations:")
print(number_matrix.toarray())
