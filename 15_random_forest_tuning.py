
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

print("RANDOM FOREST HYPERPARAMETER TUNING")
print("-" * 55)

# Load training data only
input_folder = Path("outputs/classification")

X_train = pd.read_csv(
    input_folder / "X_train_scaled.csv"
)

y_train = pd.read_csv(
    input_folder / "y_train.csv"
).iloc[:, 0]

# Define Random Forest
rf = RandomForestClassifier(
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# Parameters to investigate
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

# Cross-validation
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

# Grid search
grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=2
)

print("\nStarting hyperparameter tuning...")
print("Training records:", X_train.shape[0])
print("Parameter combinations:", 16)
print("Cross-validation folds:", 3)

grid_search.fit(X_train, y_train)

print("\nBEST PARAMETERS")
print(grid_search.best_params_)

print("\nBEST CROSS-VALIDATION MACRO F1")
print(round(grid_search.best_score_, 4))

# Save tuned model
output_folder = Path("outputs/classification/models")
output_folder.mkdir(parents=True, exist_ok=True)

joblib.dump(
    grid_search.best_estimator_,
    output_folder / "random_forest_tuned.pkl"
)

# Save all tuning results
results_df = pd.DataFrame(grid_search.cv_results_)

results_df.to_csv(
    output_folder / "random_forest_tuning_results.csv",
    index=False
)

print("\nTUNED MODEL AND RESULTS SAVED")
print("RANDOM FOREST TUNING COMPLETED")
