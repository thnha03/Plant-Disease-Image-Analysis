
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import joblib

from skimage.feature import graycomatrix, graycoprops

print("UNSEEN PLANT IMAGE TESTING")
print("=" * 55)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

project_folder = Path(r"D:\Plant_Disease_Image_Analysis")

# IMPORTANT:
# Replace this path with the location of your new leaf image.

image_path = Path(r"D:\Plant_Disease_Image_Analysis\test_leaf_2.jpg")

models_folder = project_folder / "outputs/classification/models"
classification_folder = project_folder / "outputs/classification"

# Load trained model and scaler
model = joblib.load(
    models_folder / "random_forest_tuned.pkl"
)

scaler = joblib.load(
    classification_folder / "standard_scaler.pkl"
)

mapping = pd.read_csv(
    classification_folder / "category_label_mapping.csv"
)

# Feature order must match training
feature_names = [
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

# --------------------------------------------------
# 2. CHECK IMAGE
# --------------------------------------------------

if not image_path.exists():
    raise FileNotFoundError(
        f"Image not found: {image_path}"
    )

image_bgr = cv2.imread(str(image_path))

if image_bgr is None:
    raise ValueError("Unable to read the selected image.")

print("\nImage loaded successfully.")
print("Image dimensions:", image_bgr.shape)

# --------------------------------------------------
# 3. COLOUR CONVERSION
# --------------------------------------------------

image_rgb = cv2.cvtColor(
    image_bgr, cv2.COLOR_BGR2RGB
)

image_hsv = cv2.cvtColor(
    image_rgb, cv2.COLOR_RGB2HSV
)

image_gray = cv2.cvtColor(
    image_bgr, cv2.COLOR_BGR2GRAY
)

# --------------------------------------------------
# 4. COLOUR FEATURE EXTRACTION
# --------------------------------------------------

mean_red = np.mean(image_rgb[:, :, 0])
mean_green = np.mean(image_rgb[:, :, 1])
mean_blue = np.mean(image_rgb[:, :, 2])

mean_hue = np.mean(image_hsv[:, :, 0])
mean_saturation = np.mean(image_hsv[:, :, 1])
mean_value = np.mean(image_hsv[:, :, 2])

# --------------------------------------------------
# 5. GLCM TEXTURE FEATURE EXTRACTION
# --------------------------------------------------

gray_quantized = (image_gray // 8).astype(np.uint8)

glcm = graycomatrix(
    gray_quantized,
    distances=[1],
    angles=[
        0,
        np.pi / 4,
        np.pi / 2,
        3 * np.pi / 4
    ],
    levels=32,
    symmetric=True,
    normed=True
)

contrast = np.mean(
    graycoprops(glcm, "contrast")
)

dissimilarity = np.mean(
    graycoprops(glcm, "dissimilarity")
)

homogeneity = np.mean(
    graycoprops(glcm, "homogeneity")
)

energy = np.mean(
    graycoprops(glcm, "energy")
)

# --------------------------------------------------
# 6. CREATE FEATURE DATAFRAME
# --------------------------------------------------

features = pd.DataFrame([{
    "Mean_Red": mean_red,
    "Mean_Green": mean_green,
    "Mean_Blue": mean_blue,
    "Mean_Hue": mean_hue,
    "Mean_Saturation": mean_saturation,
    "Mean_Value": mean_value,
    "GLCM_Contrast": contrast,
    "GLCM_Dissimilarity": dissimilarity,
    "GLCM_Homogeneity": homogeneity,
    "GLCM_Energy": energy
}])

features = features[feature_names]

print("\nEXTRACTED FEATURES")
print(features.to_string(index=False))

# --------------------------------------------------
# 7. FEATURE SCALING
# --------------------------------------------------

scaled_features = pd.DataFrame(
    scaler.transform(features),
    columns=features.columns
)


# --------------------------------------------------
# 8. PREDICTION
# --------------------------------------------------

prediction = int(model.predict(scaled_features)[0])

predicted_category = mapping.iloc[prediction]["Category"]

probabilities = model.predict_proba(scaled_features)[0]

confidence = probabilities[prediction] * 100

print("\nPREDICTION RESULT")
print("-" * 55)
print("Predicted category:", predicted_category)
print("Model probability for predicted class:",
      round(confidence, 2), "%")

# Show top 3 predicted categories
top_indices = np.argsort(probabilities)[::-1][:3]

print("\nTOP 3 PREDICTIONS")
for index in top_indices:
    category = mapping.iloc[int(index)]["Category"]
    probability = probabilities[index] * 100

    print(category, ":", round(probability, 2), "%")

# --------------------------------------------------
# 9. SAVE RESULT
# --------------------------------------------------


output_folder = project_folder / "outputs/unseen_image_testing"
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "unseen_image_prediction.csv"

result = pd.DataFrame([{
    "Image_Name": image_path.name,
    "Predicted_Category": predicted_category,
    "Prediction_Probability_Percent": confidence
}])

# Append new results without deleting previous predictions
if output_file.exists():
    result.to_csv(output_file, mode="a", header=False, index=False)
else:
    result.to_csv(output_file, index=False)

print("\nPrediction result saved successfully.")
print("Output:", output_file)

print("\nUNSEEN IMAGE TESTING COMPLETED")

