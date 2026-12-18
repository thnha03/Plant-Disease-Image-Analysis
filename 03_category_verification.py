from pathlib import Path

# MAIN DATASET LOCATION
dataset_path = Path(
    r"D:\Plant_Disease_Image_Analysis\Dataset\PlantVillage"
)

image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

# EXPECTED CATEGORY COUNTS AFTER DUPLICATE REMOVAL
expected_counts = {
    "Pepper__bell___Bacterial_spot": 997,
    "Pepper__bell___healthy": 1478,
    "Potato___Early_blight": 1000,
    "Potato___healthy": 152,
    "Potato___Late_blight": 1000,
    "Tomato__Target_Spot": 1404,
    "Tomato__Tomato_mosaic_virus": 373,
    "Tomato__Tomato_YellowLeaf__Curl_Virus": 3208,
    "Tomato_Bacterial_spot": 2127,
    "Tomato_Early_blight": 1000,
    "Tomato_healthy": 1585,
    "Tomato_Late_blight": 1901,
    "Tomato_Leaf_Mold": 952,
    "Tomato_Septoria_leaf_spot": 1771,
    "Tomato_Spider_mites_Two_spotted_spider_mite": 1676
}

print("CATEGORY LABEL AND IMAGE COUNT VERIFICATION")
print("-" * 60)

total_images = 0
correct_categories = 0

for category_name, expected_count in expected_counts.items():

    category_path = dataset_path / category_name

    if not category_path.is_dir():
        print(category_name, "- CATEGORY MISSING")
        continue

    images = [
        file for file in category_path.iterdir()
        if file.is_file()
        and file.suffix.lower() in image_extensions
    ]

    actual_count = len(images)
    total_images += actual_count

    if actual_count == expected_count:
        status = "PASS"
        correct_categories += 1
    else:
        status = "CHECK REQUIRED"

    print(
        f"{category_name}: {actual_count} "
        f"(Expected: {expected_count}) - {status}"
    )

print("\nFINAL SUMMARY")
print("-" * 60)
print("Total categories:", len(expected_counts))
print("Categories verified:", correct_categories)
print("Total images:", total_images)
print("Expected total images: 20624")

if correct_categories == 15 and total_images == 20624:
    print("CATEGORY VERIFICATION: SUCCESS")
else:
    print("CATEGORY VERIFICATION: CHECK REQUIRED")