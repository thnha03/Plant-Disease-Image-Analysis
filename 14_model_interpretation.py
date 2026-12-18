
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

print("RANDOM FOREST MODEL INTERPRETATION")
print("-" * 55)

# File locations
input_folder = Path("outputs/classification")
model_folder = input_folder / "models"

output_folder = Path("outputs/model_interpretation")
output_folder.mkdir(parents=True, exist_ok=True)

# Load the trained Random Forest model
model = joblib.load(
    model_folder / "random_forest.pkl"
)

# Load test data
X_test = pd.read_csv(input_folder / "X_test_scaled.csv")
y_test = pd.read_csv(
    input_folder / "y_test.csv"
).iloc[:, 0]

# Load category names
mapping = pd.read_csv(
    input_folder / "category_label_mapping.csv"
)

class_names = mapping["Category"].tolist()

# --------------------------------
# 1. FEATURE IMPORTANCE
# --------------------------------

print("\n1. FEATURE IMPORTANCE")

importance_df = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print(importance_df.to_string(index=False))

importance_df.to_csv(
    output_folder / "random_forest_feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Extracted Features")
plt.title("Random Forest Feature Importance")
plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    output_folder / "random_forest_feature_importance.png"
)

plt.show()
plt.close()

# --------------------------------
# 2. CONFUSION MATRIX
# --------------------------------

print("\n2. CONFUSION MATRIX")

y_pred = model.predict(X_test)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(len(class_names)))
)

cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
)

cm_df.to_csv(
    output_folder / "random_forest_confusion_matrix.csv"
)

fig, ax = plt.subplots(figsize=(16, 14))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=90,
    colorbar=True
)

plt.title("Random Forest Confusion Matrix")
plt.tight_layout()

plt.savefig(
    output_folder / "random_forest_confusion_matrix.png",
    dpi=200
)

plt.show()
plt.close()

print("\nMODEL INTERPRETATION COMPLETED")
print("Results saved in:", output_folder)
