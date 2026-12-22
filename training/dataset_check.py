
from pathlib import Path

dataset_path = Path("PlantVillage")

classes = [p for p in dataset_path.iterdir() if p.is_dir()]

total_images = 0

print("Number of classes:", len(classes))
print("\nImages per class:\n")

for folder in sorted(classes):
    images = [
        f for f in folder.rglob("*")
        if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    count = len(images)
    total_images += count

    print(folder.name, ":", count)

print("\nTotal images:", total_images)
