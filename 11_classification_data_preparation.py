
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

print("CLASSIFICATION DATA PREPARATION")
print("-" * 55)

# Load extracted features
file_path = Path(
    "outputs/feature_extraction/complete_dataset_features.csv"
)

df = pd.read_csv(file_path)

# Define input features
feature_columns = [
    "Mean_Red",
    "Mean_Green",
    "Mean_Blue",
    "Mean_Hue",
    "Mean_Saturation",
    "Mean_Value",
    "GLCM_Contrast",
    "GLCM_Dissimilarity",
    "GLCM_Homogeneity",
    "GLCM_Energy"
]

X = df[feature_columns]
y = df["Category"]

# Encode category labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("\nNUMBER OF FEATURES:", X.shape[1])
print("NUMBER OF CATEGORIES:", len(label_encoder.classes_))

print("\nCATEGORY ENCODING")
for category, encoded_value in zip(
    label_encoder.classes_,
    label_encoder.transform(label_encoder.classes_)
):
    print(category, ":", encoded_value)

# Split into training and testing datasets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

print("\nDATASET SPLIT")
print("Original dataset:", X.shape)
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)

# Save prepared datasets
output_folder = Path("outputs/classification")
output_folder.mkdir(parents=True, exist_ok=True)

X_train.to_csv(output_folder / "X_train.csv", index=False)
X_test.to_csv(output_folder / "X_test.csv", index=False)

pd.Series(y_train, name="Category_Encoded").to_csv(
    output_folder / "y_train.csv", index=False
)

pd.Series(y_test, name="Category_Encoded").to_csv(
    output_folder / "y_test.csv", index=False
)

# Save category mapping
mapping = pd.DataFrame({
    "Category": label_encoder.classes_,
    "Encoded_Label": range(len(label_encoder.classes_))
})

mapping.to_csv(
    output_folder / "category_label_mapping.csv",
    index=False
)

print("\nPREPARED DATASETS SAVED SUCCESSFULLY")
print("Output folder:", output_folder)
print("\nCLASSIFICATION DATA PREPARATION COMPLETED")
