
import pandas as pd
import numpy as np
from pathlib import Path

print("FEATURE DATASET VALIDATION")
print("-" * 50)

file_path = Path(
    "outputs/feature_extraction/complete_dataset_features.csv"
)

df = pd.read_csv(file_path)

print("\nDATASET INFORMATION")
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

print("\nMISSING VALUE ANALYSIS")
print(df.isnull().sum())

print("\nDUPLICATE RECORD ANALYSIS")
print("Duplicate rows:", df.duplicated().sum())

print("\nCATEGORY DISTRIBUTION")
print(df["Category"].value_counts().sort_index())

print("\nNUMERICAL FEATURE SUMMARY")
print(df.select_dtypes(include=np.number).describe())

print("\nINVALID NUMERICAL VALUES")
numeric_df = df.select_dtypes(include=np.number)

print(
    "Infinite values:",
    np.isinf(numeric_df.to_numpy()).sum()
)

print("\nFEATURE DATASET VALIDATION COMPLETED")
