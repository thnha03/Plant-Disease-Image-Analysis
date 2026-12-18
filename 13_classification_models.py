
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("PLANT DISEASE CLASSIFICATION")
print("-" * 60)

# Load scaled features and encoded labels
input_folder = Path("outputs/classification")

X_train = pd.read_csv(input_folder / "X_train_scaled.csv")
X_test = pd.read_csv(input_folder / "X_test_scaled.csv")

y_train = pd.read_csv(input_folder / "y_train.csv").iloc[:, 0]
y_test = pd.read_csv(input_folder / "y_test.csv").iloc[:, 0]

# Load category mapping
mapping = pd.read_csv(
    input_folder / "category_label_mapping.csv"
)

class_names = mapping["Category"].tolist()

print("\nTRAINING DATA:", X_train.shape)
print("TESTING DATA:", X_test.shape)
print("NUMBER OF CLASSES:", len(class_names))

# Define classification models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ),

    "SVM": SVC(
        kernel="rbf",
        C=1.0,
        class_weight="balanced"
    )
}

results = []
output_folder = Path("outputs/classification/models")
output_folder.mkdir(parents=True, exist_ok=True)

# Train and evaluate each model
for model_name, model in models.items():

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    print("Training model...")

    model.fit(X_train, y_train)

    print("Testing model...")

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

    print("\nMODEL PERFORMANCE")
    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("Macro F1 :", round(f1, 4))

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0
        )
    )

    # Save model
    model_filename = (
        model_name.lower().replace(" ", "_") + ".pkl"
    )

    joblib.dump(
        model,
        output_folder / model_filename
    )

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
        output_folder /
        (model_name.lower().replace(" ", "_") + "_confusion_matrix.csv")
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision_Macro": precision,
        "Recall_Macro": recall,
        "F1_Macro": f1
    })

# Save model comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1_Macro",
    ascending=False
)

results_df.to_csv(
    output_folder / "model_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nCLASSIFICATION COMPLETED")
print("Models and results saved in:", output_folder)
