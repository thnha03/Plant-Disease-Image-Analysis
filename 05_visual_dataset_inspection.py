from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import random

dataset_path = Path(
    r"D:\Plant_Disease_Image_Analysis\Dataset\PlantVillage"
)

image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

# Get all 15 category folders
categories = [
    folder for folder in dataset_path.iterdir()
    if folder.is_dir() and folder.name != "PlantVillage"
]

# Select one random image from each category
selected_images = []

for category in categories:

    images = [
        file for file in category.iterdir()
        if file.is_file()
        and file.suffix.lower() in image_extensions
    ]

    if images:
        selected_images.append(
            (category.name, random.choice(images))
        )

# Display selected images
plt.figure(figsize=(16, 18))

for index, (category_name, image_path) in enumerate(
    selected_images
):

    with Image.open(image_path) as img:
        image = img.convert("RGB")

    plt.subplot(5, 3, index + 1)
    plt.imshow(image)
    plt.title(category_name, fontsize=8)
    plt.axis("off")

plt.suptitle(
    "PlantVillage Dataset - Visual Sample Inspection",
    fontsize=16
)

plt.tight_layout()
plt.show()