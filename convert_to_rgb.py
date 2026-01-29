from PIL import Image
import os

folders = [
    'dataset/train/NORMAL','dataset/train/PNEUMONIA',
    'dataset/val/NORMAL','dataset/val/PNEUMONIA',
    'dataset/test/NORMAL','dataset/test/PNEUMONIA'
]

for folder in folders:
    for file in os.listdir(folder):
        img_path = os.path.join(folder, file)
        img = Image.open(img_path).convert('RGB')
        img.save(img_path)

print("All images converted to RGB ✅")