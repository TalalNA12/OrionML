from PIL import Image
import os
import zipfile

base_dir = "sample_image_dataset"
classes = ["red_class", "blue_class"]

os.makedirs(base_dir, exist_ok=True)

for class_name in classes:
    os.makedirs(os.path.join(base_dir, class_name), exist_ok=True)

# Create simple red-ish images
for i in range(20):
    img = Image.new("RGB", (64, 64), color=(255, i * 5, i * 5))
    img.save(os.path.join(base_dir, "red_class", f"red_{i}.png"))

# Create simple blue-ish images
for i in range(20):
    img = Image.new("RGB", (64, 64), color=(i * 5, i * 5, 255))
    img.save(os.path.join(base_dir, "blue_class", f"blue_{i}.png"))

zip_name = "sample_image_dataset.zip"

with zipfile.ZipFile(zip_name, "w") as zipf:
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            file_path = os.path.join(root, file)
            zipf.write(file_path, os.path.relpath(file_path, "."))

print(f"Created {zip_name}")