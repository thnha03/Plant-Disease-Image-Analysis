import os
from pathlib import Path
from PIL import Image
import hashlib
import shutil

# Dataset location
dataset_path = Path(r"D:\Plant_Disease_Image_Analysis\Dataset\PlantVillage")

# Supported image formats
image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

print("DATASET CLEANING")
print("-" * 50)

print("Dataset location:", dataset_path)
print("Dataset exists:", dataset_path.exists())


print("\nCHECKING CATEGORY FOLDERS")
print("-" * 50)

empty_folders = []
total_categories = 0

for category in sorted(dataset_path.iterdir()):

    if not category.is_dir():
        continue

    # Skip the duplicate nested PlantVillage folder
    if category.name == "PlantVillage":
        continue

    total_categories += 1

    image_files = [
        file for file in category.iterdir()
        if file.is_file() and file.suffix.lower() in image_extensions
    ]

    print(category.name, ":", len(image_files), "images")

    if len(image_files) == 0:
        empty_folders.append(category.name)

print("\nTOTAL CATEGORIES:", total_categories)
print("EMPTY FOLDERS:", len(empty_folders))

if empty_folders:
    print("Empty category names:", empty_folders)
else:
    print("No empty category folders found.")


print("\nCHECKING FOR CORRUPTED IMAGES")
print("-" * 50)

corrupted_images = []
checked_images = 0

for category in sorted(dataset_path.iterdir()):

    if not category.is_dir():
        continue

    if category.name == "PlantVillage":
        continue

    for image_file in category.iterdir():

        if image_file.is_file() and image_file.suffix.lower() in image_extensions:

            try:
                with Image.open(image_file) as img:
                    img.verify()

                checked_images += 1

            except Exception:
                corrupted_images.append(str(image_file))

            if checked_images % 500 == 0 and checked_images > 0:
                print("Successfully checked:", checked_images)

print("\nIMAGE QUALITY CHECK RESULTS")
print("-" * 50)

print("Images successfully checked:", checked_images)
print("Corrupted images found:", len(corrupted_images))

if corrupted_images:
    print("\nCorrupted image paths:")
    for image in corrupted_images:
        print(image)
else:
    print("No corrupted images found.")


def calculate_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha256.update(block)

    return sha256.hexdigest()


print("\nCHECKING FOR DUPLICATE IMAGES")
print("-" * 50)

all_images = []

for category in sorted(dataset_path.iterdir()):

    if not category.is_dir():
        continue

    if category.name == "PlantVillage":
        continue

    for image_file in category.iterdir():

        if image_file.is_file() and image_file.suffix.lower() in image_extensions:
            all_images.append(image_file)



seen_hashes = {}
duplicate_pairs = []

for i, image_file in enumerate(all_images, start=1):

    image_hash = calculate_hash(image_file)

    if image_hash in seen_hashes:

        original_file = seen_hashes[image_hash]

        duplicate_pairs.append((original_file, image_file))

    else:
        seen_hashes[image_hash] = image_file

    if i % 500 == 0 or i == len(all_images):
        print(f"Checked {i}/{len(all_images)} images")


print("\nDUPLICATE IMAGE RESULTS")
print("-" * 50)

print("Total images checked:", len(all_images))
print("Unique image contents:", len(seen_hashes))
print("Duplicate image files:", len(duplicate_pairs))

print("\nDUPLICATE FILE DETAILS")
print("-" * 50)

for original, duplicate in duplicate_pairs:

    print("\nOriginal:", original)
    print("Duplicate:", duplicate)

if len(duplicate_pairs) == 0:
    print("No exact duplicate images found.")

# BACKUP DUPLICATE IMAGES SAFELY

backup_folder = Path(
    r"D:\Plant_Disease_Image_Analysis\outputs\duplicate_images_backup"
)

backup_folder.mkdir(parents=True, exist_ok=True)

# Save a record of the duplicate files before moving them
manifest_file = backup_folder / "duplicate_images_record.txt"

with open(manifest_file, "w", encoding="utf-8") as f:
    f.write("DUPLICATE IMAGE BACKUP RECORD\n")
    f.write("=" * 50 + "\n\n")

    for original_file, duplicate_file in duplicate_pairs:
        f.write(f"Original: {original_file}\n")
        f.write(f"Backup: {duplicate_file}\n\n")

# Move duplicate copies into category-wise backup folders
moved_count = 0

for original_file, duplicate_file in duplicate_pairs:

    category_name = duplicate_file.parent.name

    category_backup = backup_folder / category_name
    category_backup.mkdir(parents=True, exist_ok=True)

    destination = category_backup / duplicate_file.name

    shutil.move(str(duplicate_file), str(destination))

    moved_count += 1

print("\nDUPLICATE BACKUP COMPLETED")
print("-" * 50)
print("Duplicate files moved:", moved_count)
print("Backup location:", backup_folder)
print("Original ZIP file remains untouched.")

# VERIFY DATASET AFTER DUPLICATE REMOVAL

remaining_images = []
unsupported_files = []
zero_byte_files = []

for category_folder in dataset_path.iterdir():

    # Skip the nested backup dataset folder
    if category_folder.is_dir() and category_folder.name != "PlantVillage":

        for image_file in category_folder.iterdir():

            if image_file.is_file():

                if image_file.suffix.lower() in image_extensions:

                    remaining_images.append(image_file)

                    if image_file.stat().st_size == 0:
                        zero_byte_files.append(image_file)

                else:
                    unsupported_files.append(image_file)


print("\nFINAL DATASET VERIFICATION")
print("-" * 50)

print("Remaining image files:", len(remaining_images))
print("Expected image files: 20624")
print("Zero-byte image files:", len(zero_byte_files))
print("Unsupported files:", len(unsupported_files))

if len(remaining_images) == 20624:
    print("Image count verification: SUCCESS")
else:
    print("Image count verification: CHECK REQUIRED")

    print("\nUNSUPPORTED FILE DETAILS")
print("-" * 50)

for file in unsupported_files:
    print("File name:", file.name)
    print("Location:", file)
    print("File extension:", file.suffix)

    # INSPECT THE UNSUPPORTED FILE

for file in unsupported_files:

    print("\nUNSUPPORTED FILE INSPECTION")
    print("-" * 50)

    print("File name:", file.name)
    print("File size:", file.stat().st_size, "bytes")
    print("Is it a directory?", file.is_dir())

    if file.is_file():
        with open(file, "rb") as f:
            content = f.read(100)

        print("First 100 bytes:", content)

# BACKUP THE EMPTY UNSUPPORTED FILE

unsupported_backup = backup_folder / "unsupported_files"
unsupported_backup.mkdir(parents=True, exist_ok=True)

for file in unsupported_files:

    destination = unsupported_backup / file.name

    shutil.move(str(file), str(destination))

    print("\nUnsupported file moved safely:")
    print("File:", file.name)
    print("Backup location:", destination)