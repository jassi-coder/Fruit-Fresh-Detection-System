
import os
import random
import shutil
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.model_selection import train_test_split

SOURCE = "clean_dataset"
OUTPUT = "fruit_data"

CLASSES = [
    "fresh_apple",
    "rotten_apple",
    "fresh_banana",
    "rotten_banana",
    "fresh_orange",
    "rotten_orange"
]

TEST_SIZE = 0.20
SEED = 42

# =====================================
# 1. Dataset Count
# =====================================

counts = {}

for class_name in CLASSES:

    folder = os.path.join(SOURCE, class_name)

    images = [
        f for f in os.listdir(folder)
        if f.lower().endswith(
            (".jpg", ".jpeg", ".png")
        )
    ]

    counts[class_name] = len(images)

print("\nDataset Count:")

for name, count in counts.items():
    print(name, ":", count)

# =====================================
# 2. Dataset Visualization
# =====================================

plt.figure(figsize=(10, 5))

plt.bar(counts.keys(), counts.values())

plt.title("Fresh Fruit Dataset Distribution")
plt.xlabel("Classes")
plt.ylabel("Number of Images")

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("dataset_distribution.png")
plt.show()

# =====================================
# 3. Train Test Split
# =====================================

random.seed(SEED)

for class_name in CLASSES:

    source_folder = os.path.join(
        SOURCE, class_name
    )

    images = [
        f for f in os.listdir(source_folder)
        if f.lower().endswith(
            (".jpg", ".jpeg", ".png")
        )
    ]

    if len(images) < 2:
        print("Not enough images:", class_name)
        continue

    train_images, test_images = train_test_split(
        images,
        test_size=TEST_SIZE,
        random_state=SEED
    )

    for split_name, split_images in [
        ("train", train_images),
        ("test", test_images)
    ]:

        destination = os.path.join(
            OUTPUT, split_name, class_name
        )

        os.makedirs(destination, exist_ok=True)

        for image_name in split_images:

            source_path = os.path.join(
                source_folder, image_name
            )

            destination_path = os.path.join(
                destination, image_name
            )

            shutil.copy2(
                source_path,
                destination_path
            )

    print(
        class_name,
        "Train:", len(train_images),
        "Test:", len(test_images)
    )

print("\nDataset split completed!")
print("Output folder:", OUTPUT)
