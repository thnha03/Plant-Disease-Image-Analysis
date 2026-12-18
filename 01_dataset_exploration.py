
import os
from pathlib import Path

# ==========================================
# 1. DEFINE DATASET PATH
# ==========================================

dataset_path = Path(
    r"D:\Plant_Disease_Image_Analysis\Dataset\PlantVillage"
)
inner_folder = dataset_path / "PlantVillage"
image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

# ==========================================
# 2. CHECK WHETHER THE PATH EXISTS
# ==========================================

if not dataset_path.exists():
    print("Dataset path does not exist. Check the path.")

else:

    print("=" * 60)
    print("PLANT DISEASE DATASET EXPLORATION")
    print("=" * 60)

    print("\nDataset location:", dataset_path)

    # ==========================================
    # 3. DISPLAY FOLDER STRUCTURE
    # ==========================================

    print("\nFOLDERS PRESENT IN DATASET:\n")

    for folder in sorted(dataset_path.iterdir()):

        if folder.is_dir():
            print("Folder:", folder.name)

    # ==========================================
    # 4. COUNT IMAGES IN EACH CATEGORY
    # ==========================================

    print("\nIMAGE COUNT BY CATEGORY")
    print("-" * 60)

    total_images = 0
    total_categories = 0

    for folder in sorted(dataset_path.iterdir()):

        if folder.is_dir():

            # Skip the additional nested PlantVillage folder
            # during this first outer-folder inspection.
            if folder.name == "PlantVillage":
                continue

            images = [
                file for file in folder.rglob("*")
                if file.is_file()
                and file.suffix.lower() in image_extensions
            ]

            count = len(images)

            print(f"{folder.name}: {count} images")

            total_images += count
            total_categories += 1

    # ==========================================
    # 5. DISPLAY DATASET SUMMARY
    # ==========================================

    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    print("Total categories:", total_categories)
    print("Total images:", total_images)

    print("\nDataset inspection completed!")


# ==========================================
# 6. INSPECT NESTED PLANTVILLAGE FOLDER
# ==========================================

nested_folder = dataset_path / "PlantVillage"

print("\nNESTED PLANTVILLAGE FOLDER CHECK")
print("-" * 50)

if nested_folder.exists():

    nested_total = 0

    for folder in sorted(nested_folder.iterdir()):

        if folder.is_dir():

            images = [
                file for file in folder.rglob("*")
                if file.is_file()
                and file.suffix.lower() in image_extensions
            ]

            count = len(images)
            nested_total += count

            print(f"{folder.name}: {count} images")

    print("-" * 50)
    print("Nested folder total:", nested_total)

else:
    print("Nested folder does not exist.")



# ==========================================
# 7. VERIFY WHETHER BOTH DATASETS MATCH
# ==========================================

import hashlib


def calculate_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha256.update(block)

    return sha256.hexdigest()


print("\nVERIFYING DATASET COPIES")
print("-" * 50)

print("Preparing image list...")

comparison_items = []

for category in sorted(dataset_path.iterdir()):

    if not category.is_dir():
        continue

    if category.name == "PlantVillage":
        continue

    inner_category = inner_folder / category.name

    outer_files = {
        f.name: f for f in category.iterdir()
        if f.is_file() and f.suffix.lower() in image_extensions
    }

    inner_files = {}

    if inner_category.exists():
        inner_files = {
            f.name: f for f in inner_category.iterdir()
            if f.is_file() and f.suffix.lower() in image_extensions
        }

    all_names = sorted(set(outer_files) | set(inner_files))

    for filename in all_names:
        comparison_items.append((
            outer_files.get(filename),
            inner_files.get(filename)
        ))

same_images = 0
different_images = 0

total_images = len(comparison_items)

print("Total image comparisons:", total_images)
print("Starting verification...\n")

for i, (outer_file, inner_file) in enumerate(comparison_items, start=1):

    if outer_file is None or inner_file is None:
        different_images += 1

    else:
        hash1 = calculate_hash(outer_file)
        hash2 = calculate_hash(inner_file)

        if hash1 == hash2:
            same_images += 1
        else:
            different_images += 1

    if i % 100 == 0 or i == total_images:
        print(f"Verified {i}/{total_images} images")

print("\n" + "-" * 50)
print("VERIFICATION COMPLETED")
print("IDENTICAL IMAGES:", same_images)
print("DIFFERENT OR UNMATCHED:", different_images)
print("-" * 50)

