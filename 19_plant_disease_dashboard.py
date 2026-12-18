
# ============================================================
# PLANT DISEASE IMAGE ANALYSIS - INTERACTIVE DASHBOARD
# M.Tech Data Science Project
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import cv2
import joblib

from pathlib import Path
from PIL import Image
from skimage.feature import graycomatrix, graycoprops

# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

PROJECT_FOLDER = Path(__file__).resolve().parent

OUTPUT_FOLDER = PROJECT_FOLDER / "outputs"

FEATURE_FILE = (
    OUTPUT_FOLDER
    / "feature_extraction"
    / "complete_dataset_features.csv"
)

MODEL_FOLDER = OUTPUT_FOLDER / "classification" / "models"

UNSEEN_FOLDER = OUTPUT_FOLDER / "unseen_image_testing"

# ------------------------------------------------------------
# 2. PAGE CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="Plant Disease Image Analysis",
    page_icon="🌿",
    layout="wide"
)

# ------------------------------------------------------------
# 3. DASHBOARD TITLE
# ------------------------------------------------------------

st.title("🌿 Plant Disease Image Analysis")
st.subheader("Digital Image Processing and Machine Learning")

st.markdown("""
This interactive dashboard presents the complete workflow of
plant disease image analysis, including image preprocessing,
feature extraction, classification, model evaluation and
unseen image prediction.
""")

st.divider()

st.success("Dashboard application initialized successfully!")


# ------------------------------------------------------------
# 4. DATASET OVERVIEW
# ------------------------------------------------------------

st.header("1. Dataset Overview")

# Load extracted feature dataset
@st.cache_data
def load_feature_data():
    return pd.read_csv(FEATURE_FILE)

try:
    feature_data = load_feature_data()

    total_images = len(feature_data)
    total_categories = feature_data["Category"].nunique()
    total_features = 10

    # Dataset summary metrics
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Images", f"{total_images:,}")
    col2.metric("Plant Categories", total_categories)
    col3.metric("Extracted Features", total_features)

    col4, col5, col6 = st.columns(3)

    col4.metric("Training Images", "16,499")
    col5.metric("Testing Images", "4,125")
    col6.metric("Missing Values", int(feature_data.isnull().sum().sum()))

    st.subheader("Dataset Information")

    st.write(
        f"The dataset contains **{total_images:,} images** "
        f"belonging to **{total_categories} plant categories**."
    )

    st.write(
        "Each image is represented using 10 extracted features: "
        "6 colour features and 4 GLCM texture features."
    )

    # Category distribution
    st.subheader("Image Distribution Across Plant Categories")

    category_counts = (
        feature_data["Category"]
        .value_counts()
        .reset_index()
    )

    category_counts.columns = ["Category", "Image Count"]

    fig = px.bar(
        category_counts,
        x="Category",
        y="Image Count",
        color="Image Count",
        title="Number of Images in Each Plant Category",
        text="Image Count"
    )

    fig.update_layout(
        xaxis_title="Plant Categories",
        yaxis_title="Number of Images",
        xaxis_tickangle=-45,
        height=600
    )

    st.plotly_chart(fig, use_container_width=True)

    # Show dataset preview
    with st.expander("View Feature Dataset Sample"):
        st.dataframe(feature_data.head(10), use_container_width=True)

except Exception as e:
    st.error(f"Unable to load dataset: {e}")


# ------------------------------------------------------------
# 5. IMAGE PREPROCESSING DEMONSTRATION
# ------------------------------------------------------------

st.divider()
st.header("2. Image Preprocessing and Enhancement")

st.markdown("""
Image preprocessing prepares plant images for further analysis.
The following operations demonstrate colour conversion,
enhancement, denoising, sharpening and edge detection.
""")

# Get available plant categories
dataset_folder = PROJECT_FOLDER / "sample_images" / "PlantVillage"
categories = sorted([
    folder.name
    for folder in dataset_folder.iterdir()
    if folder.is_dir() and folder.name != "PlantVillage"
])

selected_category = st.selectbox(
    "Select a Plant Category",
    categories
)

category_folder = dataset_folder / selected_category

image_files = sorted([
    file for file in category_folder.iterdir()
    if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
])

if image_files:

    selected_image = st.selectbox(
        "Select a Sample Image",
        image_files,
        format_func=lambda x: x.name
    )

    # Read original image
    original = cv2.imread(str(selected_image))

    if original is not None:

        original_rgb = cv2.cvtColor(
            original, cv2.COLOR_BGR2RGB
        )

        gray = cv2.cvtColor(
            original, cv2.COLOR_BGR2GRAY
        )

        # Original Grayscale Histogram

        st.subheader("Grayscale Histogram")

        fig_hist, ax_hist = plt.subplots(figsize=(9, 4))

        ax_hist.hist(
            gray.ravel(),
            bins=256,
            range=(0, 256)
        )

        ax_hist.set_title("Grayscale Image Histogram")
        ax_hist.set_xlabel("Pixel Intensity")
        ax_hist.set_ylabel("Number of Pixels")
        ax_hist.set_xlim(0, 255)

        st.pyplot(fig_hist)
        plt.close(fig_hist)

                # Fourier Low-Pass Filtering

        st.subheader("Fourier Low-Pass Filtering")

        rows, cols = gray.shape
        crow, ccol = rows // 2, cols // 2

        radius = 30

        low_pass_mask = np.zeros((rows, cols), np.uint8)

        cv2.circle(
            low_pass_mask,
            (ccol, crow),
            radius,
            1,
            -1
        )

        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)

        low_filtered = np.fft.ifft2(
            np.fft.ifftshift(fshift * low_pass_mask)
        )

        low_filtered = np.abs(low_filtered)

        low_filtered = cv2.normalize(
            low_filtered,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        st.image(
            low_filtered,
            caption="Fourier Low-Pass Filtered Image",
            use_container_width=True
        )
        # Fourier High-Pass Filtering

        st.subheader("Fourier High-Pass Filtering")

        high_pass_mask = 1 - low_pass_mask

        high_filtered = np.fft.ifft2(
            np.fft.ifftshift(fshift * high_pass_mask)
        )

        high_filtered = np.abs(high_filtered)

        high_filtered = cv2.normalize(
            high_filtered,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        st.image(
            high_filtered,
            caption="Fourier High-Pass Filtered Image",
            use_container_width=True
        )

                # JPEG Compression Comparison

        st.subheader("JPEG Compression Comparison")

        compression_qualities = [95, 70, 40]

        compression_columns = st.columns(3)

        for i, quality in enumerate(compression_qualities):

            success, encoded_image = cv2.imencode(
                ".jpg",
                cv2.cvtColor(original, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, quality]
            )

            if success:
                compressed_size = len(encoded_image) / 1024

                decoded_image = cv2.imdecode(
                    encoded_image,
                    cv2.IMREAD_COLOR
                )

                decoded_rgb = cv2.cvtColor(
                    decoded_image,
                    cv2.COLOR_BGR2RGB
                )

                with compression_columns[i]:
                    st.image(
                        decoded_rgb,
                        caption=f"Quality {quality} | {compressed_size:.2f} KB",
                        use_container_width=True
                    )
        # Morphological Operations

        st.subheader("Morphological Operations")

        _, morph_binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        kernel = np.ones((5, 5), np.uint8)

        erosion = cv2.erode(morph_binary, kernel, iterations=1)

        dilation = cv2.dilate(morph_binary, kernel, iterations=1)

        opening = cv2.morphologyEx(
            morph_binary,
            cv2.MORPH_OPEN,
            kernel
        )

        closing = cv2.morphologyEx(
            morph_binary,
            cv2.MORPH_CLOSE,
            kernel
        )

        morph_columns = st.columns(4)

        morph_images = [
            ("Erosion", erosion),
            ("Dilation", dilation),
            ("Opening", opening),
            ("Closing", closing)
        ]

        for i, (name, image) in enumerate(morph_images):
            with morph_columns[i]:
                st.image(
                    image,
                    caption=name,
                    use_container_width=True
                )

        hsv = cv2.cvtColor(
            original, cv2.COLOR_BGR2HSV
        )

        hsv_display = cv2.cvtColor(
            hsv, cv2.COLOR_HSV2RGB
        )

        # Histogram equalization
        equalized = cv2.equalizeHist(gray)

        # Gaussian denoising
        denoised = cv2.GaussianBlur(
            original_rgb, (5, 5), 0
        )

        # Laplacian sharpening
        laplacian = cv2.Laplacian(
            gray, cv2.CV_64F
        )

        sharpened = np.clip(
            gray.astype(np.float64) - laplacian,
            0, 255
        ).astype(np.uint8)

               # Fourier transform
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)

        magnitude_spectrum = 20 * np.log(
            np.abs(f_shift) + 1
        )

        magnitude_spectrum = cv2.normalize(
            magnitude_spectrum,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

    

        # Otsu thresholding
        _, otsu = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # Canny edge detection
        canny = cv2.Canny(gray, 100, 200)

        # Sobel edge detection
        sobel_x = cv2.Sobel(
            gray, cv2.CV_64F, 1, 0, ksize=3
        )

        sobel_y = cv2.Sobel(
            gray, cv2.CV_64F, 0, 1, ksize=3
        )

        sobel = cv2.magnitude(sobel_x, sobel_y)

        sobel = cv2.normalize(
            sobel, None, 0, 255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        st.subheader("Original Plant Image")

        st.image(
            original_rgb,
            caption=f"Original Image: {selected_image.name}",
            use_container_width=True
        )

        st.subheader("Colour Space Conversion")

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                original_rgb,
                caption="Original RGB Image",
                use_container_width=True
            )

        with col2:
            st.image(
                hsv_display,
                caption="HSV Colour Representation",
                use_container_width=True
            )

        st.subheader("Image Enhancement and Denoising")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.image(
                equalized,
                caption="Histogram Equalization",
                use_container_width=True
            )

        with col2:
            st.image(
                denoised,
                caption="Gaussian Denoising",
                use_container_width=True
            )

        with col3:
            st.image(
                sharpened,
                caption="Laplacian Sharpening",
                use_container_width=True
            )

        st.subheader("Frequency Domain Analysis")

        st.image(
            magnitude_spectrum,
            caption="Fourier Transform - Magnitude Spectrum",
            use_container_width=True
        )

        st.subheader("Image Segmentation and Edge Detection")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.image(
                otsu,
                caption="Otsu Thresholding",
                use_container_width=True
            )

        with col2:
            st.image(
                canny,
                caption="Canny Edge Detection",
                use_container_width=True
            )

        with col3:
            st.image(
                sobel,
                caption="Sobel Edge Detection",
                use_container_width=True
            )

        st.info(
            "These are interactive demonstrations using one selected "
            "dataset image. The original dataset images are not modified."
        )

    else:
        st.error("Unable to read the selected image.")

else:
    st.warning("No supported images found in this category.")



# ------------------------------------------------------------
# 6. FEATURE ANALYSIS AND VISUALIZATION
# ------------------------------------------------------------

st.divider()
st.header("3. Feature Extraction and Analysis")

st.markdown("""
This section analyses the colour and texture characteristics
extracted from all 20,624 plant images.
""")

if "feature_data" in locals():

    # Define feature groups
    color_features = [
        "Mean_Red",
        "Mean_Green",
        "Mean_Blue",
        "Mean_Hue",
        "Mean_Saturation",
        "Mean_Value"
    ]

    texture_features = [
        "GLCM_Contrast",
        "GLCM_Dissimilarity",
        "GLCM_Homogeneity",
        "GLCM_Energy"
    ]

    # ----------------------------------------
    # Colour Feature Analysis
    # ----------------------------------------

    st.subheader("Colour Feature Distribution")

    selected_color = st.selectbox(
        "Select a Colour Feature",
        color_features
    )

    fig_color = px.box(
        feature_data,
        x="Category",
        y=selected_color,
        color="Category",
        title=f"Distribution of {selected_color} Across Plant Categories"
    )

    fig_color.update_layout(
        xaxis_tickangle=-45,
        height=600,
        showlegend=False
    )

    st.plotly_chart(
        fig_color,
        use_container_width=True
    )

    # ----------------------------------------
    # Texture Feature Analysis
    # ----------------------------------------

    st.subheader("GLCM Texture Feature Distribution")

    selected_texture = st.selectbox(
        "Select a Texture Feature",
        texture_features
    )

    fig_texture = px.box(
        feature_data,
        x="Category",
        y=selected_texture,
        color="Category",
        title=f"Distribution of {selected_texture} Across Plant Categories"
    )

    fig_texture.update_layout(
        xaxis_tickangle=-45,
        height=600,
        showlegend=False
    )

    st.plotly_chart(
        fig_texture,
        use_container_width=True
    )

    # ----------------------------------------
    # Feature Correlation Analysis
    # ----------------------------------------

    st.subheader("Feature Correlation Heatmap")

    correlation_matrix = feature_data[
        color_features + texture_features
    ].corr()

    fig_corr = px.imshow(
        correlation_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Correlation Between Colour and Texture Features"
    )

    fig_corr.update_layout(height=700)

    st.plotly_chart(
        fig_corr,
        use_container_width=True
    )

    # ----------------------------------------
    # Average Features by Category
    # ----------------------------------------

    st.subheader("Average Feature Values by Plant Category")

    category_means = (
        feature_data.groupby("Category")[
            color_features + texture_features
        ].mean().reset_index()
    )

    selected_average_feature = st.selectbox(
        "Select a Feature for Category Comparison",
        color_features + texture_features
    )

    fig_average = px.bar(
        category_means,
        x="Category",
        y=selected_average_feature,
        color=selected_average_feature,
        title=f"Average {selected_average_feature} by Plant Category"
    )

    fig_average.update_layout(
        xaxis_tickangle=-45,
        height=600
    )

    st.plotly_chart(
        fig_average,
        use_container_width=True
    )

    with st.expander("View Average Feature Values"):
        st.dataframe(
            category_means,
            use_container_width=True
        )

else:
    st.warning("Feature dataset is not available.")


# ------------------------------------------------------------
# 7. CLASSIFICATION MODEL PERFORMANCE
# ------------------------------------------------------------

st.divider()
st.header("4. Classification Model Performance")

st.markdown("""
Five machine learning models were evaluated using the same
test dataset. Their performance is compared using accuracy,
macro precision, macro recall and macro F1-score.
""")

comparison_file = (
    MODEL_FOLDER / "final_model_comparison.csv"
)

if comparison_file.exists():

    model_results = pd.read_csv(comparison_file)

    # Display best model
    best_model = model_results.loc[
        model_results["F1_Macro"].idxmax()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Best Performing Model",
        best_model["Model"]
    )

    col2.metric(
        "Best Accuracy",
        f'{best_model["Accuracy"] * 100:.2f}%'
    )

    col3.metric(
        "Best Macro F1",
        f'{best_model["F1_Macro"] * 100:.2f}%'
    )

    # Model performance table
    st.subheader("Model Evaluation Results")

    display_results = model_results.copy()

    metric_columns = [
        "Accuracy",
        "Precision_Macro",
        "Recall_Macro",
        "F1_Macro"
    ]

    for column in metric_columns:
        display_results[column] = (
            display_results[column] * 100
        ).round(2)

    st.dataframe(
        display_results,
        use_container_width=True
    )

    # Accuracy comparison
    st.subheader("Accuracy Comparison")

    fig_accuracy = px.bar(
        model_results,
        x="Model",
        y="Accuracy",
        color="Accuracy",
        text=model_results["Accuracy"].apply(
            lambda x: f"{x * 100:.2f}%"
        ),
        title="Accuracy of Five Classification Models"
    )

    fig_accuracy.update_layout(
        yaxis_title="Accuracy",
        yaxis_tickformat=".0%",
        height=450
    )

    st.plotly_chart(
        fig_accuracy,
        use_container_width=True
    )

    # Compare all evaluation metrics
    st.subheader("Comparison of Evaluation Metrics")

    metric_comparison = model_results.melt(
        id_vars="Model",
        value_vars=metric_columns,
        var_name="Evaluation Metric",
        value_name="Score"
    )

    fig_metrics = px.bar(
        metric_comparison,
        x="Model",
        y="Score",
        color="Evaluation Metric",
        barmode="group",
        title="Precision, Recall, F1-score and Accuracy Comparison"
    )

    fig_metrics.update_layout(
        yaxis_title="Score",
        yaxis_tickformat=".0%",
        xaxis_tickangle=-20,
        height=550
    )

    st.plotly_chart(
        fig_metrics,
        use_container_width=True
    )

    st.success(
        f'Best model selected: {best_model["Model"]}'
    )

else:
    st.warning("Model comparison CSV file not found.")


# ------------------------------------------------------------
# 8. CONFUSION MATRIX AND CLASSIFICATION REPORT
# ------------------------------------------------------------

st.divider()
st.header("5. Confusion Matrix and Classification Report")

st.markdown("""
This section evaluates the predictions made by the
Tuned Random Forest model across all 15 plant categories.

The confusion matrix shows correct and incorrect predictions,
while the classification report provides precision, recall,
F1-score and support for each category.
""")

confusion_file = (
    MODEL_FOLDER / "tuned_model_confusion_matrix.csv"
)

report_file = (
    MODEL_FOLDER / "tuned_model_classification_report.txt"
)

# Confusion Matrix
if confusion_file.exists():

    st.subheader("Confusion Matrix")

    confusion_data = pd.read_csv(confusion_file, index_col=0)

    fig_cm = px.imshow(
        confusion_data,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Blues",
        title="Tuned Random Forest - Confusion Matrix",
        labels={
            "x": "Predicted Category",
            "y": "Actual Category",
            "color": "Number of Images"
        }
    )

    fig_cm.update_layout(
        height=750,
        xaxis_tickangle=-45
    )

    st.plotly_chart(
        fig_cm,
        use_container_width=True
    )

else:
    st.warning("Confusion matrix file not found.")

# Classification Report
if report_file.exists():

    st.subheader("Classification Report")

    with open(report_file, "r", encoding="utf-8") as file:
        report_text = file.read()

    st.code(report_text, language="text")

else:
    st.warning("Classification report file not found.")


# ------------------------------------------------------------
# 9. RANDOM FOREST FEATURE IMPORTANCE
# ------------------------------------------------------------

st.divider()
st.header("6. Random Forest Feature Importance")

st.markdown("""
Feature importance identifies which image features contributed
most to the predictions made by the Random Forest classifier.

Higher importance values indicate greater contribution to
the model's predictive decisions.
""")

importance_file = (
    OUTPUT_FOLDER
    / "model_interpretation"
    / "random_forest_feature_importance.csv"
)

if importance_file.exists():

    importance_data = pd.read_csv(importance_file)

    st.subheader("Feature Importance Ranking")

    # Identify the feature and importance columns
    st.write("Available columns:", list(importance_data.columns))

    st.dataframe(
        importance_data,
        use_container_width=True
    )

    # Use the first column as feature names
    # and the second column as importance values
    feature_column = importance_data.columns[0]
    importance_column = importance_data.columns[1]

    importance_data = importance_data.sort_values(
        by=importance_column,
        ascending=True
    )

    fig_importance = px.bar(
        importance_data,
        x=importance_column,
        y=feature_column,
        orientation="h",
        color=importance_column,
        color_continuous_scale="Viridis",
        title="Random Forest Feature Importance"
    )

    fig_importance.update_layout(
        xaxis_title="Importance Score",
        yaxis_title="Image Features",
        height=550
    )

    st.plotly_chart(
        fig_importance,
        use_container_width=True
    )

else:
    st.warning("Random Forest feature importance file not found.")


# ------------------------------------------------------------
# 10. UNSEEN PLANT IMAGE PREDICTION
# ------------------------------------------------------------

st.divider()
st.header("7. Unseen Plant Image Prediction")

st.markdown("""
Upload a new plant leaf image to predict its category using
the trained Tuned Random Forest classifier.

The system extracts six colour features and four GLCM
texture features before making the prediction.
""")

model_file = MODEL_FOLDER / "random_forest_tuned_compressed.pkl"

scaler_file = (
    OUTPUT_FOLDER / "classification" / "standard_scaler.pkl"
)

mapping_file = (
    OUTPUT_FOLDER / "classification" / "category_label_mapping.csv"
)

uploaded_image = st.file_uploader(
    "Upload a plant leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_image is not None:

    if (
        model_file.exists()
        and scaler_file.exists()
        and mapping_file.exists()
    ):

        # Load trained components
        model = joblib.load(model_file)
        scaler = joblib.load(scaler_file)
        mapping = pd.read_csv(mapping_file)

        # Read uploaded image
        image_bytes = np.frombuffer(
            uploaded_image.getvalue(),
            np.uint8
        )

        image_bgr = cv2.imdecode(
            image_bytes,
            cv2.IMREAD_COLOR
        )

        if image_bgr is not None:

            image_rgb = cv2.cvtColor(
                image_bgr,
                cv2.COLOR_BGR2RGB
            )

            st.subheader("Uploaded Plant Image")

            st.image(
                image_rgb,
                caption=uploaded_image.name,
                use_container_width=True
            )

            # Extract colour features
            image_hsv = cv2.cvtColor(
                image_rgb,
                cv2.COLOR_RGB2HSV
            )

            gray = cv2.cvtColor(
                image_rgb,
                cv2.COLOR_RGB2GRAY
            )

            gray_quantized = (gray // 8).astype(np.uint8)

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

            # Build the same 10 features used during training
            features = pd.DataFrame([{
                "Mean_Red": image_rgb[:, :, 0].mean(),
                "Mean_Green": image_rgb[:, :, 1].mean(),
                "Mean_Blue": image_rgb[:, :, 2].mean(),
                "Mean_Hue": image_hsv[:, :, 0].mean(),
                "Mean_Saturation": image_hsv[:, :, 1].mean(),
                "Mean_Value": image_hsv[:, :, 2].mean(),
                "GLCM_Contrast": graycoprops(
                    glcm, "contrast"
                ).mean(),
                "GLCM_Dissimilarity": graycoprops(
                    glcm, "dissimilarity"
                ).mean(),
                "GLCM_Homogeneity": graycoprops(
                    glcm, "homogeneity"
                ).mean(),
                "GLCM_Energy": graycoprops(
                    glcm, "energy"
                ).mean()
            }])

            # Scale features
            scaled_features = pd.DataFrame(
                scaler.transform(features),
                columns=features.columns
            )

            # Predict category
            prediction = int(
                model.predict(scaled_features)[0]
            )

            probabilities = model.predict_proba(
                scaled_features
            )[0]

            predicted_category = mapping.iloc[
                prediction
            ]["Category"]

            confidence = probabilities.max() * 100

            st.divider()

            st.subheader("Prediction Result")

            st.success(
                f"Predicted Category: {predicted_category}"
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            # Show top three predictions
            st.subheader("Top 3 Predicted Categories")

            top_indices = np.argsort(
                probabilities
            )[::-1][:3]

            top_results = []

            for index in top_indices:

                class_label = int(model.classes_[index])

                category = mapping.iloc[
                    class_label
                ]["Category"]

                probability = probabilities[index] * 100

                top_results.append({
                    "Category": category,
                    "Confidence (%)": round(
                        probability, 2
                    )
                })

            st.dataframe(
                pd.DataFrame(top_results),
                use_container_width=True
            )

            st.info(
                "This is an experimental image classification "
                "result. Prediction confidence is not a guarantee "
                "that the predicted disease is correct."
            )

        else:
            st.error("Unable to read the uploaded image.")

    else:
        st.error(
            "One or more required model, scaler or mapping files "
            "could not be found. Please check their paths."
        )
