from pathlib import Path
from torchvision import transforms, datasets
from torch.utils.data import DataLoader

BASE_DIR= Path(__file__).parent.parent

train_transform =transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(
     mean=[0.485, 0.456, 0.406],
     std=[0.229, 0.224, 0.225]
     )
])
val_transform= transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
train_dataset= datasets.ImageFolder(
    root= BASE_DIR/"PlantVillage"/"train",
    transform= train_transform
    )
val_dataset= datasets.ImageFolder(
    root= BASE_DIR/"PlantVillage"/"val",
    transform= val_transform
    )
test_dataset= datasets.ImageFolder(
    root= BASE_DIR/"PlantVillage"/"test",
    transform= val_transform
    )

train_loader= DataLoader(
    dataset= train_dataset,
    batch_size=32,
    shuffle=True
)
val_loader= DataLoader(
    dataset= val_dataset,
    batch_size=32,
    shuffle= False
)
test_loader= DataLoader(
    dataset= test_dataset,
    batch_size=32,
    shuffle= False
)
images, labels = next(iter(train_loader))

print("Images shape:", images.shape)
print("Labels shape:", labels.shape)
print("Image data type:", images.dtype)
print("Labels data type:", labels.dtype)