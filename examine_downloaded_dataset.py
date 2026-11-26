import pandas as pd

# Load the downloaded dataset
df = pd.read_csv("Mental_Health_6Class_Final_Cleaned.csv")

# Display basic information
print("DATASET SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nDATA TYPES:")
print(df.dtypes)

print("\nLABEL DISTRIBUTION:")
print(df["Emotion"].value_counts())

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nFIRST FIVE RECORDS:")
print(df[["Text", "Emotion"]].head())