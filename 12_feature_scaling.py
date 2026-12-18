
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import joblib

print("FEATURE SCALING")
print("-" * 50)

# Load training and testing features
input_folder = Path("outputs/classification")

X_train = pd.read_csv(input_folder / "X_train.csv")
X_test = pd.read_csv(input_folder / "X_test.csv")

print("\nORIGINAL TRAINING DATA")
print(X_train.head())

# Create scaler
scaler = StandardScaler()

# Fit only on training data
X_train_scaled = scaler.fit_transform(X_train)

# Transform testing data using the same scaler
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrames
X_train_scaled = pd.DataFrame(
    X_train_scaled,
    columns=X_train.columns
)

X_test_scaled = pd.DataFrame(
    X_test_scaled,
    columns=X_test.columns
)

# Save scaled datasets
output_folder = Path("outputs/classification")

X_train_scaled.to_csv(
    output_folder / "X_train_scaled.csv",
    index=False
)

X_test_scaled.to_csv(
    output_folder / "X_test_scaled.csv",
    index=False
)

# Save scaler for future use
joblib.dump(
    scaler,
    output_folder / "standard_scaler.pkl"
)

print("\nSCALED DATASET INFORMATION")
print("Training shape:", X_train_scaled.shape)
print("Testing shape:", X_test_scaled.shape)

print("\nSCALED TRAINING FEATURE MEANS")
print(X_train_scaled.mean().round(4))

print("\nSCALED TRAINING FEATURE STANDARD DEVIATIONS")
print(X_train_scaled.std().round(4))

print("\nFEATURE SCALING COMPLETED SUCCESSFULLY")
