
import torch
import torch.nn as nn
from torchvision import models
from preprocessing import train_loader, val_loader, test_loader

from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

# ---------------------------------
# 1. Project paths and configuration
# ---------------------------------

BASE_DIR = Path(__file__).parent.parent
MODEL_DIR = BASE_DIR / "models"
VIS_DIR = BASE_DIR / "visualizations"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

epochs = 5
num_classes = 15
learning_rate = 0.001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---------------------------------
# 2. Load pretrained ResNet50
# ---------------------------------

model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, num_classes)

# Freeze pretrained layers
for param in model.parameters():
    param.requires_grad = False

# Train only the new classifier
for param in model.fc.parameters():
    param.requires_grad = True

model = model.to(device)

# ---------------------------------
# 3. Loss function and optimizer
# ---------------------------------

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.fc.parameters(),
    lr=learning_rate
)

# ---------------------------------
# 4. Training and validation
# ---------------------------------

best_val_accuracy = 0.0
history = []

for epoch in range(epochs):

    # Training
    model.train()

    # Keep frozen BatchNorm layers unchanged
    model.bn1.eval()
    model.layer1.eval()
    model.layer2.eval()
    model.layer3.eval()
    model.layer4.eval()

    running_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        predicted = outputs.argmax(dim=1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()

    train_loss = running_loss / len(train_loader)
    train_accuracy = 100 * train_correct / train_total

    # Validation
    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predicted = outputs.argmax(dim=1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    avg_val_loss = val_loss / len(val_loader)
    val_accuracy = 100 * val_correct / val_total

    print(f"\nEpoch [{epoch+1}/{epochs}]")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {avg_val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": avg_val_loss,
        "val_accuracy": val_accuracy
    })

    # Save the best model
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_to_idx": train_loader.dataset.class_to_idx,
            "classes": train_loader.dataset.classes,
            "epoch": epoch + 1,
            "val_accuracy": val_accuracy
        }, MODEL_DIR / "resnet50_best.pth")

        print("Best model saved!")

# ---------------------------------
# 5. Save training history
# ---------------------------------

import csv

with open(BASE_DIR / "training_history.csv", "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=history[0].keys()
    )

    writer.writeheader()
    writer.writerows(history)

# ---------------------------------
# 6. Load best model for testing
# ---------------------------------

checkpoint = torch.load(
    MODEL_DIR / "resnet50_best.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# ---------------------------------
# 7. Evaluate on test dataset
# ---------------------------------

test_loss = 0.0
correct = 0
total = 0

all_labels = []
all_predictions = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        test_loss += loss.item()

        predicted = outputs.argmax(dim=1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        all_labels.extend(labels.cpu().tolist())
        all_predictions.extend(predicted.cpu().tolist())

avg_test_loss = test_loss / len(test_loader)
test_accuracy = 100 * correct / total

print("\n========== FINAL TEST RESULTS ==========")
print(f"Test Loss: {avg_test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.2f}%")

# ---------------------------------
# 8. Classification report
# ---------------------------------

class_names = test_loader.dataset.classes

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(num_classes)),
    target_names=class_names,
    zero_division=0
)

print("\nClassification Report:")
print(report)

with open(VIS_DIR / "classification_report.txt", "w") as file:
    file.write(report)

# ---------------------------------
# 9. Confusion matrix
# ---------------------------------

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(num_classes))
)

plt.figure(figsize=(16, 14))

plt.imshow(cm, interpolation="nearest")
plt.title("ResNet50 Confusion Matrix")
plt.colorbar()

plt.xticks(
    range(num_classes),
    class_names,
    rotation=90
)

plt.yticks(
    range(num_classes),
    class_names
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()

plt.savefig(VIS_DIR / "confusion_matrix.png")
plt.close()

print("\nConfusion matrix saved!")
print("Classification report saved!")
print("Training completed successfully!")
