
from icrawler.builtin import BingImageCrawler
import os

# Dataset location
DATASET_PATH = "dataset"

# 6 classes with search queries
classes = {
    "fresh_apple": "fresh red apple fruit",
    "rotten_apple": "rotten decayed apple fruit",
    "fresh_banana": "fresh yellow banana fruit",
    "rotten_banana": "rotten black spoiled banana fruit",
    "fresh_orange": "fresh orange fruit",
    "rotten_orange": "rotten moldy spoiled orange fruit"
}

# Images per class
IMAGES_PER_CLASS = 200

for class_name, query in classes.items():

    folder_path = os.path.join(
        DATASET_PATH, class_name
    )

    os.makedirs(folder_path, exist_ok=True)

    print("\nDownloading:", class_name)

    crawler = BingImageCrawler(
        storage={
            "root_dir": folder_path
        }
    )

    crawler.crawl(
        keyword=query,
        max_num=IMAGES_PER_CLASS
    )

    print("Completed:", class_name)

print("\nDataset collection completed!")
