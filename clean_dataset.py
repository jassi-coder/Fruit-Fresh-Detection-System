
import os
import hashlib
import shutil
from PIL import Image

SOURCE = "dataset"
DESTINATION = "clean_dataset"

MIN_SIZE = 100

classes = [
    "fresh_apple",
    "rotten_apple",
    "fresh_banana",
    "rotten_banana",
    "fresh_orange",
    "rotten_orange"
]

# Exact duplicate detection
seen_hashes = set()

total_valid = 0
total_invalid = 0
total_duplicates = 0

for class_name in classes:

    source_folder = os.path.join(SOURCE, class_name)
    destination_folder = os.path.join(
        DESTINATION, class_name
    )

    os.makedirs(destination_folder, exist_ok=True)

    print("\nChecking:", class_name)

    valid = 0

    for filename in os.listdir(source_folder):

        file_path = os.path.join(
            source_folder, filename
        )

        try:
            # Check image validity
            with Image.open(file_path) as img:
                img.verify()

            # Reopen image after verify
            with Image.open(file_path) as img:
                width, height = img.size

                if width < MIN_SIZE or height < MIN_SIZE:
                    print("Small image:", filename)
                    total_invalid += 1
                    continue

                # Convert image to RGB
                img = img.convert("RGB")

                # Hash image pixels for exact duplicate detection
                image_hash = hashlib.sha256(
                    img.tobytes()
                ).hexdigest()

                if image_hash in seen_hashes:
                    print("Duplicate:", filename)
                    total_duplicates += 1
                    continue

                seen_hashes.add(image_hash)

                # Save cleaned image
                save_path = os.path.join(
                    destination_folder,
                    filename.rsplit(".", 1)[0] + ".jpg"
                )

                img.save(save_path, "JPEG", quality=95)

                valid += 1
                total_valid += 1

        except Exception:
            print("Invalid image:", filename)
            total_invalid += 1

    print("Valid images:", valid)

print("\n========== DATASET REPORT ==========")
print("Total valid images:", total_valid)
print("Invalid images:", total_invalid)
print("Exact duplicates:", total_duplicates)
print("===================================")
print("Clean dataset saved in:", DESTINATION)
