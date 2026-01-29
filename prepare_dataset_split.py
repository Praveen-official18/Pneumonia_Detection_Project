import os
import shutil
import random

# ----------------------------
# SETTINGS
# ----------------------------
merged_folder = "dataset_raw/merged"  # Ungaloda merged NORMAL & PNEUMONIA images folder
output_folder = "dataset"             # Final train/val/test folder
split_ratio = (0.7, 0.15, 0.15)      # train / val / test

# ----------------------------
# CREATE OUTPUT FOLDERS
# ----------------------------
for split in ["train", "val", "test"]:
    for category in ["NORMAL", "PNEUMONIA"]:
        folder = os.path.join(output_folder, split, category)
        os.makedirs(folder, exist_ok=True)

# ----------------------------
# FUNCTION TO SPLIT IMAGES
# ----------------------------
def split_data(category):
    category_folder = os.path.join(merged_folder, category)
    images = os.listdir(category_folder)
    random.shuffle(images)

    total = len(images)
    train_end = int(total * split_ratio[0])
    val_end = train_end + int(total * split_ratio[1])

    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split_name, split_images in splits.items():
        for img in split_images:
            src = os.path.join(category_folder, img)
            dst = os.path.join(output_folder, split_name, category, img)
            shutil.copy2(src, dst)

# ----------------------------
# SPLIT BOTH CATEGORIES
# ----------------------------
split_data("NORMAL")
split_data("PNEUMONIA")

print("Dataset split complete! Check 'dataset/' folder.")
