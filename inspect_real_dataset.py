import pandas as pd

# Load the downloaded dataset
df = pd.read_csv("Mental_Health_6Class_Final_Cleaned.csv")

# Display basic information
print("DATASET SHAPE")
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nDATA TYPES")
print(df.dtypes)

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nLABEL DISTRIBUTION")
for column in df.columns:
    if df[column].nunique() <= 20:
        print(f"\n{column}")
        print(df[column].value_counts())
        # Check duplicate text
print("\nDUPLICATE TEXT")
print(df["Text"].duplicated().sum())

# Check text length
df["Text_Length"] = df["Text"].astype(str).str.len()

print("\nTEXT LENGTH SUMMARY")
print(df["Text_Length"].describe())

# Check unique labels
print("\nUNIQUE EMOTIONS")
print(df["Emotion"].unique())
# Display 3 examples from each emotion category

for emotion in df["Emotion"].unique():

    print("\nEMOTION:", emotion)

    examples = df[df["Emotion"] == emotion]["Text"].head(3)

    for example in examples:
        print("-", example)