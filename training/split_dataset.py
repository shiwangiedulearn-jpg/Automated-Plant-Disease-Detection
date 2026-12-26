from pathlib import Path
import random
import shutil

BASE_DIR= Path(__file__).parent.parent
RAW_DIR= BASE_DIR / "PlantVillage" / "raw"
class_folders=[]
for item in RAW_DIR.iterdir():
    if item.is_dir():
        class_folders.append(item)
print("Number of classes: ", len(class_folders))
random.seed(42)
for item in class_folders:
    image_paths=[]
    train_dir = BASE_DIR / "PlantVillage" / "train" / item.name
    val_dir = BASE_DIR / "PlantVillage" / "val" / item.name
    test_dir = BASE_DIR / "PlantVillage" / "test" / item.name
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    for file in item.iterdir():
        if file.is_file() and file.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            image_paths.append(file)
    random.shuffle(image_paths)
    total_images= len(image_paths)
    train_count= int(total_images* 0.70)
    val_count= int(total_images* 0.15)
    test_count= total_images- train_count - val_count
    train_images= image_paths[:train_count]
    val_images= image_paths[train_count: train_count +val_count]
    test_images= image_paths[train_count+ val_count:]
    for image in train_images:
        shutil.copy2(image, train_dir / image.name)
    for image in val_images:
        shutil.copy2(image, val_dir / image.name)
    for image in test_images:
        shutil.copy2(image, test_dir / image.name)
    print(len(train_images))
    print(len(val_images))
    print(len(test_images))
    print(len(train_images) + len(val_images) + len(test_images))
    print("----------------------------------------------------------------------")