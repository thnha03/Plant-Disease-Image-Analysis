
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("TUNED RANDOM FOREST - FINAL EVALUATION")
print("-" * 55)

# Load tuned model
model_path = Path(
    "outputs/classification/models/random_forest_tuned.pkl"
)

model = joblib.load(model_path)

# Load test data
input_folder = Path("outputs/classification")

X_test = pd.read_csv(
    input_folder / "X_test_scaled.csv"
)

y_test = pd.read_csv(
    input_folder / "y_test.csv"
).iloc[:, 0]

# Load category names
mapping = pd.read_csv(
    input_folder / "category_label_mapping.csv"
)

class_names = mapping["Category"].tolist()

# Predictions
y_pred = model.predict(X_test)

# Evaluation metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

print("\nFINAL TEST PERFORMANCE")
print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("Macro F1 :", round(f1, 4))

print("\nCLASSIFICATION REPORT")

report = classification_report(
    y_test,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
)

print(report)

# Save evaluation results
output_folder = Path("outputs/classification/models")

with open(
    output_folder / "tuned_model_classification_report.txt",
    "w"
) as file:
    file.write(report)

# Save confusion matrix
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
    output_folder / "tuned_model_confusion_matrix.csv"
)

# Save summary metrics
summary = pd.DataFrame([{
    "Model": "Tuned Random Forest",
    "Accuracy": accuracy,
    "Precision_Macro": precision,
    "Recall_Macro": recall,
    "F1_Macro": f1
}])

summary.to_csv(
    output_folder / "tuned_model_final_evaluation.csv",
    index=False
)

print("\nEVALUATION FILES SAVED SUCCESSFULLY")
print("\nTUNED MODEL EVALUATION COMPLETED")
