
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

print("FEATURE ANALYSIS")
print("-" * 50)

# Load the complete extracted feature dataset
file_path = Path(
    "outputs/feature_extraction/complete_dataset_features.csv"
)

df = pd.read_csv(file_path)

# Create output folder
output_folder = Path("outputs/feature_analysis")
output_folder.mkdir(parents=True, exist_ok=True)

# Select numerical features
features = [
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

print("\n1. FEATURE INFORMATION")
print("Total images:", len(df))
print("Total categories:", df["Category"].nunique())
print("Total numerical features:", len(features))

# Feature averages for each category
print("\n2. AVERAGE FEATURES BY CATEGORY")

category_means = df.groupby("Category")[features].mean()

print(category_means.round(2))

category_means.to_csv(
    output_folder / "category_feature_averages.csv"
)

# Plot 1: Colour feature distributions
colour_features = [
    "Mean_Red",
    "Mean_Green",
    "Mean_Blue",
    "Mean_Hue",
    "Mean_Saturation",
    "Mean_Value"
]

df[colour_features].hist(
    figsize=(12, 8),
    bins=30
)

plt.suptitle("Distribution of Colour Features")
plt.tight_layout()

plt.savefig(
    output_folder / "colour_feature_distributions.png"
)

plt.show()
plt.close()

# Plot 2: Texture feature distributions
texture_features = [
    "GLCM_Contrast",
    "GLCM_Dissimilarity",
    "GLCM_Homogeneity",
    "GLCM_Energy"
]

df[texture_features].hist(
    figsize=(12, 6),
    bins=30
)

plt.suptitle("Distribution of GLCM Texture Features")
plt.tight_layout()

plt.savefig(
    output_folder / "texture_feature_distributions.png"
)

plt.show()
plt.close()

# Plot 3: Feature correlation heatmap
correlation = df[features].corr()

plt.figure(figsize=(11, 8))

plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(features)),
    features,
    rotation=45,
    ha="right"
)

plt.yticks(range(len(features)), features)

plt.title("Correlation Between Extracted Features")

plt.tight_layout()

plt.savefig(
    output_folder / "feature_correlation_heatmap.png"
)

plt.show()
plt.close()

print("\nFEATURE ANALYSIS COMPLETED")
print("Output folder:", output_folder)
