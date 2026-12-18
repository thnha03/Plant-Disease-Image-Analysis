
from pathlib import Path
import cv2
import numpy as np
import csv
from skimage.feature import graycomatrix, graycoprops

print("BATCH FEATURE EXTRACTION")
print("-" * 50)

dataset_path = Path(
    r"D:\Plant_Disease_Image_Analysis\Dataset\PlantVillage"
)

output_folder = Path("outputs/feature_extraction")
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "complete_dataset_features.csv"

image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

categories = [
    folder for folder in dataset_path.iterdir()
    if folder.is_dir() and folder.name != "PlantVillage"
]

total_images = sum(
    1 for category in categories
    for file in category.iterdir()
    if file.is_file() and file.suffix.lower() in image_extensions
)

processed = 0
failed = 0

print("Categories:", len(categories))
print("Total images:", total_images)

with open(output_file, "w", newline="", encoding="utf-8") as csvfile:

    fieldnames = [
        "Image_Name", "Category",
        "Mean_Red", "Mean_Green", "Mean_Blue",
        "Mean_Hue", "Mean_Saturation", "Mean_Value",
        "GLCM_Contrast", "GLCM_Dissimilarity",
        "GLCM_Homogeneity", "GLCM_Energy"
    ]

    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()

    for category in categories:

        print("\nProcessing:", category.name, flush=True)

        for image_path in category.iterdir():

            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in image_extensions:
                continue

            try:
                image_bgr = cv2.imread(str(image_path))

                if image_bgr is None:
                    failed += 1
                    continue

                image_rgb = cv2.cvtColor(
                    image_bgr, cv2.COLOR_BGR2RGB
                )

                image_hsv = cv2.cvtColor(
                    image_rgb, cv2.COLOR_RGB2HSV
                )

                image_gray = cv2.cvtColor(
                    image_bgr, cv2.COLOR_BGR2GRAY
                )

                # Colour features
                mean_red = np.mean(image_rgb[:, :, 0])
                mean_green = np.mean(image_rgb[:, :, 1])
                mean_blue = np.mean(image_rgb[:, :, 2])

                mean_hue = np.mean(image_hsv[:, :, 0])
                mean_saturation = np.mean(image_hsv[:, :, 1])
                mean_value = np.mean(image_hsv[:, :, 2])

                # Reduce grayscale levels from 256 to 32
                gray_quantized = (image_gray // 8).astype(np.uint8)

                # GLCM texture analysis in four directions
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

                writer.writerow({
                    "Image_Name": image_path.name,
                    "Category": category.name,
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
                })

                processed += 1

                if processed % 500 == 0:
                    csvfile.flush()
                    print(
                        f"Processed {processed}/{total_images} images",
                        flush=True
                    )

            except Exception as error:
                failed += 1
                print(
                    "Error processing:",
                    image_path.name,
                    error,
                    flush=True
                )

print("\nBATCH FEATURE EXTRACTION SUMMARY")
print("-" * 50)
print("Total images:", total_images)
print("Successfully processed:", processed)
print("Failed images:", failed)
print("CSV columns:", 12)
print("Output file:", output_file)

print("\nBATCH FEATURE EXTRACTION COMPLETED")
