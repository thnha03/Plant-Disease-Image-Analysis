
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

print("FINAL CLASSIFICATION MODEL COMPARISON")
print("=" * 60)

# Project folders
classification_folder = Path("outputs/classification")
models_folder = classification_folder / "models"

# Load test data
X_test = pd.read_csv(classification_folder / "X_test_scaled.csv")
y_test = pd.read_csv(classification_folder / "y_test.csv").iloc[:, 0]

# Model filenames
model_files = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl",
    "SVM": "svm.pkl",
    "Tuned Random Forest": "random_forest_tuned.pkl"
}

results = []

# Evaluate every model on the same test dataset
for model_name, filename in model_files.items():

    print(f"\nEvaluating: {model_name}")

    model_path = models_folder / filename
    model = joblib.load(model_path)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, average="macro", zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, average="macro", zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, average="macro", zero_division=0
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision_Macro": precision,
        "Recall_Macro": recall,
        "F1_Macro": f1
    })

# Create comparison dataframe
comparison_df = pd.DataFrame(results)

# Sort models by macro F1-score
comparison_df = comparison_df.sort_values(
    by="F1_Macro", ascending=False
)

print("\nFINAL MODEL PERFORMANCE COMPARISON")
print("-" * 60)
print(comparison_df.to_string(index=False))

# Identify best model
best_model = comparison_df.iloc[0]

print("\nBEST PERFORMING MODEL")
print("-" * 60)
print("Model:", best_model["Model"])
print("Accuracy:", round(best_model["Accuracy"], 4))
print("Macro F1:", round(best_model["F1_Macro"], 4))

# Save comparison results
output_csv = models_folder / "final_model_comparison.csv"
comparison_df.to_csv(output_csv, index=False)

# Create comparison graph
plt.figure(figsize=(12, 6))

x = range(len(comparison_df))
width = 0.35

plt.bar(
    [i - width/2 for i in x],
    comparison_df["Accuracy"],
    width,
    label="Accuracy"
)

plt.bar(
    [i + width/2 for i in x],
    comparison_df["F1_Macro"],
    width,
    label="Macro F1-score"
)

plt.xticks(
    list(x),
    comparison_df["Model"],
    rotation=20,
    ha="right"
)

plt.ylabel("Performance Score")
plt.xlabel("Classification Models")
plt.title("Comparison of Classification Models")
plt.ylim(0, 1)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

output_graph = models_folder / "final_model_comparison.png"
plt.savefig(output_graph, dpi=300)
plt.show()

print("\nCOMPARISON FILES SAVED SUCCESSFULLY")
print("CSV:", output_csv)
print("Graph:", output_graph)

print("\nFINAL MODEL COMPARISON COMPLETED")
