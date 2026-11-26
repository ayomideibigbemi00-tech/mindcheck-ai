import pandas as pd

# Load the dataset
df = pd.read_csv("Mental_Health_6Class_Final_Cleaned.csv")

# Calculate text length
df["Text_Length"] = df["Text"].astype("string").str.len()

print("DATA QUALITY AUDIT")
print("-------------------")

# Check duplicate records
print("\nDUPLICATE TEXTS:")
print(df["Text"].duplicated().sum())

# Examine text length
print("\nTEXT LENGTH STATISTICS:")
print(df["Text_Length"].describe())

# Calculate category percentages
print("\nCATEGORY PERCENTAGES:")
print(
    df["Emotion"].value_counts(normalize=True) * 100
)

# Check empty text records
print("\nEMPTY TEXT RECORDS:")
print(df["Text"].str.strip().eq("").sum())

# Check unique categories
print("\nUNIQUE EMOTION LABELS:")
print(df["Emotion"].unique())

# Check whether the index column is unique
print("\nUNIQUE INDEX VALUES:")
print(df["Unnamed: 0"].is_unique)