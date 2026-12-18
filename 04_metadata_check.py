from pathlib import Path

dataset_path = Path(
    r"D:\Plant_Disease_Image_Analysis\Dataset\PlantVillage"
)

metadata_extensions = {
    ".csv", ".xlsx", ".xls", ".json", ".xml", ".txt"
}

print("DATASET METADATA CHECK")
print("-" * 50)

metadata_files = []

# Check the dataset root and the 15 category folders
for folder in dataset_path.iterdir():

    if folder.is_dir() and folder.name != "PlantVillage":

        for file in folder.iterdir():

            if file.is_file() and file.suffix.lower() in metadata_extensions:
                metadata_files.append(file)

# Also check files directly inside the dataset root
for file in dataset_path.iterdir():

    if file.is_file() and file.suffix.lower() in metadata_extensions:
        metadata_files.append(file)

if metadata_files:
    print("Metadata files found:", len(metadata_files))

    for file in metadata_files:
        print(file.name, "-", file.parent.name)
else:
    print("No separate metadata files found.")

print("\nMETADATA CHECK COMPLETED")