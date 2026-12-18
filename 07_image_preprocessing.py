from pathlib import Path
from PIL import Image
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt

dataset_path = Path(
    r"D:\Plant_Disease_Image_Analysis\Dataset\PlantVillage"
)

image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

# IMAGE DIMENSION ANALYSIS

# IMAGE DIMENSION ANALYSIS

dimension_counts = Counter()
total_images = 0

print("\nSTARTING IMAGE DIMENSION ANALYSIS")
print("-" * 50)

for category_folder in dataset_path.iterdir():

    if category_folder.is_dir() and category_folder.name != "PlantVillage":

        for image_file in category_folder.iterdir():

            if image_file.is_file() and image_file.suffix.lower() in image_extensions:

                try:
                    with Image.open(image_file) as img:
                        dimension_counts[img.size] += 1

                    total_images += 1

                    # Display progress after every 500 images
                    if total_images % 500 == 0:
                        print("Images analysed:", total_images, flush=True)

                except Exception as e:
                    print("Error reading:", image_file.name)
                    print("Reason:", e)

print("\nORIGINAL IMAGE DIMENSION ANALYSIS")
print("-" * 50)

print("Total images analysed:", total_images)

print("\nImage dimensions and their counts:")

for dimension, count in dimension_counts.most_common():
    print(dimension, ":", count)

print("\nNumber of different image dimensions:", len(dimension_counts))
print("\nDIMENSION ANALYSIS COMPLETED")

# RGB AND HSV COLOUR SPACE CONVERSION

import cv2

print("\nRGB AND HSV CONVERSION")
print("-" * 50)

# Select one sample image
sample_category = "Tomato_healthy"

category_path = dataset_path / sample_category

sample_images = [
    file for file in category_path.iterdir()
    if file.is_file()
    and file.suffix.lower() in image_extensions
]

sample_image_path = sample_images[0]

# Read image using OpenCV
image_bgr = cv2.imread(str(sample_image_path))

# Convert BGR to RGB
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

# Convert RGB to HSV
image_hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)

print("Sample category:", sample_category)
print("Image:", sample_image_path.name)
print("Original dimensions:", image_rgb.shape)
print("RGB dimensions:", image_rgb.shape)
print("HSV dimensions:", image_hsv.shape)

# Display RGB and HSV images
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(image_rgb)
plt.title("RGB Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(image_hsv)
plt.title("HSV Image")
plt.axis("off")

plt.tight_layout()
plt.show()

print("\nRGB AND HSV CONVERSION COMPLETED")

# DISPLAY RGB AND INDIVIDUAL HSV CHANNELS

h, s, v = cv2.split(image_hsv)

plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(image_rgb)
plt.title("Original RGB Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(h, cmap="gray")
plt.title("Hue Channel")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(s, cmap="gray")
plt.title("Saturation Channel")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(v, cmap="gray")
plt.title("Value Channel")
plt.axis("off")

plt.tight_layout()
plt.show()

# GRAYSCALE CONVERSION

print("\nGRAYSCALE CONVERSION")
print("-" * 50)

# Convert RGB image to grayscale
image_gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

print("Original RGB dimensions:", image_rgb.shape)
print("Grayscale dimensions:", image_gray.shape)

print("Grayscale pixel intensity range:",
      image_gray.min(), "to", image_gray.max())

# Display RGB and grayscale images
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image_rgb)
plt.title("Original RGB Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(image_gray, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")

plt.tight_layout()
plt.show()

print("\nGRAYSCALE CONVERSION COMPLETED")

# HISTOGRAM ANALYSIS

print("\nHISTOGRAM ANALYSIS")
print("-" * 50)

plt.figure(figsize=(12, 5))

# Grayscale histogram
plt.subplot(1, 2, 1)
plt.hist(image_gray.ravel(), bins=256, range=(0, 256))
plt.title("Grayscale Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixels")

# RGB histogram
plt.subplot(1, 2, 2)

colors = ("red", "green", "blue")

for i, color in enumerate(colors):
    histogram = cv2.calcHist(
        [image_rgb], [i], None, [256], [0, 256]
    )
    plt.plot(histogram, color=color, label=color.upper())

plt.title("RGB Colour Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixels")
plt.legend()

plt.tight_layout()
plt.show()

print("HISTOGRAM ANALYSIS COMPLETED")

# IMAGE ENHANCEMENT USING HISTOGRAM EQUALIZATION

print("\nIMAGE ENHANCEMENT")
print("-" * 50)

# Apply histogram equalization
enhanced_image = cv2.equalizeHist(image_gray)

print("Original grayscale shape:", image_gray.shape)
print("Enhanced image shape:", enhanced_image.shape)

# Display comparison
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(image_gray, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(enhanced_image, cmap="gray")
plt.title("Histogram Equalized Image")
plt.axis("off")

plt.tight_layout()
plt.show()

print("IMAGE ENHANCEMENT COMPLETED")

# IMAGE DENOISING USING GAUSSIAN BLUR

print("\nIMAGE DENOISING")
print("-" * 50)

# Apply Gaussian Blur
denoised_image = cv2.GaussianBlur(
    image_gray,
    (5, 5),
    0
)

print("Original image shape:", image_gray.shape)
print("Denoised image shape:", denoised_image.shape)

# Display comparison
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(image_gray, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(denoised_image, cmap="gray")
plt.title("Gaussian Denoised Image")
plt.axis("off")

plt.tight_layout()
plt.show()

print("IMAGE DENOISING COMPLETED")

# IMAGE SHARPENING USING LAPLACIAN FILTER

print("\nIMAGE SHARPENING")
print("-" * 50)

# Apply Laplacian filter
laplacian = cv2.Laplacian(
    image_gray,
    cv2.CV_64F
)

# Convert Laplacian result to 8-bit
laplacian_abs = cv2.convertScaleAbs(laplacian)

# Sharpen the original grayscale image
sharpened_image = cv2.addWeighted(
    image_gray, 1.5,
    laplacian_abs, -0.5,
    0
)

print("Original image shape:", image_gray.shape)
print("Sharpened image shape:", sharpened_image.shape)

# Display comparison
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(image_gray, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(sharpened_image, cmap="gray")
plt.title("Sharpened Image")
plt.axis("off")

plt.tight_layout()
plt.show()

print("IMAGE SHARPENING COMPLETED")

# FREQUENCY DOMAIN ANALYSIS USING FOURIER TRANSFORM

print("\nFOURIER TRANSFORM ANALYSIS")
print("-" * 50)

# Apply 2D Fourier Transform
f_transform = np.fft.fft2(image_gray)

# Shift zero frequency to the centre
f_shift = np.fft.fftshift(f_transform)

# Calculate magnitude spectrum
magnitude_spectrum = 20 * np.log(
    np.abs(f_shift) + 1
)

print("Original image shape:", image_gray.shape)
print("Fourier transform shape:", f_transform.shape)

# Display original image and frequency spectrum
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(image_gray, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(magnitude_spectrum, cmap="gray")
plt.title("Fourier Magnitude Spectrum")
plt.axis("off")

plt.tight_layout()
plt.show()

print("FOURIER TRANSFORM ANALYSIS COMPLETED")

# FREQUENCY DOMAIN FILTERING

print("\nFREQUENCY DOMAIN FILTERING")
print("-" * 50)

rows, cols = image_gray.shape
crow, ccol = rows // 2, cols // 2

# Create circular low-pass mask
low_pass_mask = np.zeros((rows, cols), np.uint8)
cv2.circle(low_pass_mask, (ccol, crow), 30, 1, -1)

# Apply low-pass filter
low_pass_result = f_shift * low_pass_mask
low_pass_image = np.fft.ifft2(
    np.fft.ifftshift(low_pass_result)
)
low_pass_image = np.abs(low_pass_image)

# Create high-pass mask
high_pass_mask = 1 - low_pass_mask

# Apply high-pass filter
high_pass_result = f_shift * high_pass_mask
high_pass_image = np.fft.ifft2(
    np.fft.ifftshift(high_pass_result)
)
high_pass_image = np.abs(high_pass_image)

print("Low-pass filtering completed")
print("High-pass filtering completed")

# Display results
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(image_gray, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(low_pass_image, cmap="gray")
plt.title("Low-pass Filtered Image")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(high_pass_image, cmap="gray")
plt.title("High-pass Filtered Image")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(high_pass_mask, cmap="gray")
plt.title("High-pass Frequency Mask")
plt.axis("off")

plt.tight_layout()
plt.show()

print("FREQUENCY DOMAIN FILTERING COMPLETED")

# IMAGE COMPRESSION USING JPEG

import os

print("\nIMAGE COMPRESSION")
print("-" * 50)

# Create output directory
compression_folder = Path("outputs/image_compression")
compression_folder.mkdir(parents=True, exist_ok=True)

# Convert RGB image to BGR for OpenCV saving
image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

# Save compressed images at different quality levels
quality_levels = [95, 70, 40]

original_size = os.path.getsize(sample_image_path)

print("Original image size:", round(original_size / 1024, 2), "KB")

for quality in quality_levels:

    output_path = compression_folder / f"compressed_quality_{quality}.jpg"

    cv2.imwrite(
        str(output_path),
        image_bgr,
        [cv2.IMWRITE_JPEG_QUALITY, quality]
    )

    compressed_size = os.path.getsize(output_path)

    print(
        f"JPEG Quality {quality}: "
        f"{round(compressed_size / 1024, 2)} KB"
    )

print("\nIMAGE COMPRESSION COMPLETED")

# IMAGE SEGMENTATION USING OTSU THRESHOLDING

print("\nIMAGE SEGMENTATION - OTSU THRESHOLDING")
print("-" * 50)

# Apply Otsu thresholding
threshold_value, otsu_image = cv2.threshold(
    image_gray,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

print("Otsu threshold value:", threshold_value)
print("Original image shape:", image_gray.shape)
print("Segmented image shape:", otsu_image.shape)

# Display results
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(image_gray, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(otsu_image, cmap="gray")
plt.title("Otsu Threshold Segmentation")
plt.axis("off")

plt.tight_layout()
plt.show()

print("OTSU THRESHOLDING COMPLETED")

# EDGE DETECTION USING CANNY

print("\nEDGE DETECTION - CANNY")
print("-" * 50)

# Apply Canny edge detection
canny_edges = cv2.Canny(
    image_gray,
    100,
    200
)

print("Original image shape:", image_gray.shape)
print("Canny edge image shape:", canny_edges.shape)

# Display results
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(image_gray, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(canny_edges, cmap="gray")
plt.title("Canny Edge Detection")
plt.axis("off")

plt.tight_layout()
plt.show()

print("CANNY EDGE DETECTION COMPLETED")

# EDGE DETECTION USING SOBEL OPERATOR

print("\nEDGE DETECTION - SOBEL")
print("-" * 50)

# Calculate horizontal and vertical gradients
sobel_x = cv2.Sobel(
    image_gray,
    cv2.CV_64F,
    1, 0,
    ksize=3
)

sobel_y = cv2.Sobel(
    image_gray,
    cv2.CV_64F,
    0, 1,
    ksize=3
)

# Convert gradient results to 8-bit images
sobel_x = cv2.convertScaleAbs(sobel_x)
sobel_y = cv2.convertScaleAbs(sobel_y)

# Combine horizontal and vertical gradients
sobel_combined = cv2.addWeighted(
    sobel_x, 0.5,
    sobel_y, 0.5,
    0
)

print("Original image shape:", image_gray.shape)
print("Sobel X shape:", sobel_x.shape)
print("Sobel Y shape:", sobel_y.shape)
print("Combined Sobel shape:", sobel_combined.shape)

# Display results
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(image_gray, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(sobel_x, cmap="gray")
plt.title("Sobel X - Vertical Edges")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(sobel_y, cmap="gray")
plt.title("Sobel Y - Horizontal Edges")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(sobel_combined, cmap="gray")
plt.title("Combined Sobel Edges")
plt.axis("off")

plt.tight_layout()
plt.show()

print("SOBEL EDGE DETECTION COMPLETED")

# MORPHOLOGICAL OPERATIONS - EROSION AND DILATION

print("\nMORPHOLOGICAL OPERATIONS")
print("-" * 50)

# Create a structuring element
kernel = np.ones((3, 3), np.uint8)

# Apply erosion
erosion = cv2.erode(
    otsu_image,
    kernel,
    iterations=1
)

# Apply dilation
dilation = cv2.dilate(
    otsu_image,
    kernel,
    iterations=1
)

print("Original binary image shape:", otsu_image.shape)
print("Erosion image shape:", erosion.shape)
print("Dilation image shape:", dilation.shape)

# Display results
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(otsu_image, cmap="gray")
plt.title("Original Otsu Binary Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(erosion, cmap="gray")
plt.title("Erosion")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(dilation, cmap="gray")
plt.title("Dilation")
plt.axis("off")

plt.tight_layout()
plt.show()

print("MORPHOLOGICAL OPERATIONS COMPLETED")

# MORPHOLOGICAL OPENING AND CLOSING

print("\nMORPHOLOGICAL OPENING AND CLOSING")
print("-" * 50)

# Create structuring element
kernel = np.ones((3, 3), np.uint8)

# Apply opening
opening = cv2.morphologyEx(
    otsu_image,
    cv2.MORPH_OPEN,
    kernel
)

# Apply closing
closing = cv2.morphologyEx(
    otsu_image,
    cv2.MORPH_CLOSE,
    kernel
)

print("Original image shape:", otsu_image.shape)
print("Opening image shape:", opening.shape)
print("Closing image shape:", closing.shape)

# Display results
plt.figure(figsize=(12, 8))

plt.subplot(1, 3, 1)
plt.imshow(otsu_image, cmap="gray")
plt.title("Original Binary Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(opening, cmap="gray")
plt.title("Morphological Opening")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(closing, cmap="gray")
plt.title("Morphological Closing")
plt.axis("off")

plt.tight_layout()
plt.show()

print("OPENING AND CLOSING COMPLETED")

# COLOUR FEATURE EXTRACTION

print("\nCOLOUR FEATURE EXTRACTION")
print("-" * 50)

# Calculate RGB mean values
mean_red = np.mean(image_rgb[:, :, 0])
mean_green = np.mean(image_rgb[:, :, 1])
mean_blue = np.mean(image_rgb[:, :, 2])

# Calculate HSV mean values
mean_hue = np.mean(image_hsv[:, :, 0])
mean_saturation = np.mean(image_hsv[:, :, 1])
mean_value = np.mean(image_hsv[:, :, 2])

# Display extracted features
print("RGB COLOUR FEATURES")
print("Mean Red:", round(mean_red, 2))
print("Mean Green:", round(mean_green, 2))
print("Mean Blue:", round(mean_blue, 2))

print("\nHSV COLOUR FEATURES")
print("Mean Hue:", round(mean_hue, 2))
print("Mean Saturation:", round(mean_saturation, 2))
print("Mean Value:", round(mean_value, 2))

print("\nCOLOUR FEATURE EXTRACTION COMPLETED")

# SHAPE FEATURE EXTRACTION

print("\nSHAPE FEATURE EXTRACTION")
print("-" * 50)

# Find external contours from the binary image
contours, hierarchy = cv2.findContours(
    otsu_image,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# Check whether contours exist
if len(contours) > 0:

    # Select the largest contour
    largest_contour = max(contours, key=cv2.contourArea)

    # Calculate shape features
    area = cv2.contourArea(largest_contour)
    perimeter = cv2.arcLength(largest_contour, True)

    x, y, width, height = cv2.boundingRect(largest_contour)

    aspect_ratio = width / height if height != 0 else 0

    print("Number of contours:", len(contours))
    print("Largest contour area:", round(area, 2))
    print("Largest contour perimeter:", round(perimeter, 2))
    print("Bounding box width:", width)
    print("Bounding box height:", height)
    print("Aspect ratio:", round(aspect_ratio, 2))

    # Draw largest contour
    contour_image = image_rgb.copy()

    cv2.drawContours(
        contour_image,
        [largest_contour],
        -1,
        (255, 0, 0),
        2
    )

    # Display result
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(otsu_image, cmap="gray")
    plt.title("Binary Segmented Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(contour_image)
    plt.title("Detected Largest Contour")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

else:
    print("No contours detected.")

print("SHAPE FEATURE EXTRACTION COMPLETED")

# TEXTURE FEATURE EXTRACTION USING GLCM

from skimage.feature import graycomatrix, graycoprops

print("\nTEXTURE FEATURE EXTRACTION - GLCM")
print("-" * 50)

# Convert grayscale image to 8-bit unsigned integer
gray_image = image_gray.astype(np.uint8)

# Calculate Gray-Level Co-occurrence Matrix
glcm = graycomatrix(
    gray_image,
    distances=[1],
    angles=[0],
    levels=256,
    symmetric=True,
    normed=True
)

# Extract texture features
contrast = graycoprops(glcm, "contrast")[0, 0]
dissimilarity = graycoprops(glcm, "dissimilarity")[0, 0]
homogeneity = graycoprops(glcm, "homogeneity")[0, 0]
energy = graycoprops(glcm, "energy")[0, 0]

# Display results
print("Contrast:", round(contrast, 4))
print("Dissimilarity:", round(dissimilarity, 4))
print("Homogeneity:", round(homogeneity, 4))
print("Energy:", round(energy, 4))

print("\nTEXTURE FEATURE EXTRACTION COMPLETED")

# SAVE EXTRACTED FEATURES TO CSV

import pandas as pd

print("\nSAVING EXTRACTED FEATURES")
print("-" * 50)

features = {
    "Image_Name": sample_image_path.name,
    "Category": sample_category,

    "Mean_Red": mean_red,
    "Mean_Green": mean_green,
    "Mean_Blue": mean_blue,

    "Mean_Hue": mean_hue,
    "Mean_Saturation": mean_saturation,
    "Mean_Value": mean_value,

    "Contour_Area": area,
    "Contour_Perimeter": perimeter,
    "Bounding_Box_Width": width,
    "Bounding_Box_Height": height,
    "Aspect_Ratio": aspect_ratio,

    "GLCM_Contrast": contrast,
    "GLCM_Dissimilarity": dissimilarity,
    "GLCM_Homogeneity": homogeneity,
    "GLCM_Energy": energy
}

features_df = pd.DataFrame([features])

# Create output directory
output_folder = Path("outputs/feature_extraction")
output_folder.mkdir(parents=True, exist_ok=True)

# Save CSV
output_file = output_folder / "sample_extracted_features.csv"

features_df.to_csv(output_file, index=False)

print("Extracted features saved successfully!")
print("File location:", output_file)
print("Number of rows:", len(features_df))
print("Number of columns:", len(features_df.columns))

print("\nFEATURE SAVING COMPLETED")