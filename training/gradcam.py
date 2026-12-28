import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import models, transforms
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

model = models.resnet50(weights= None)
model.fc= nn.Linear(model.fc.in_features, 15)

BASE_DIR = Path(__file__).parent.parent

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint_path = BASE_DIR / "models" / "resnet50_best.pth"

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)
model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(device)
model.eval()

class_names = checkpoint["classes"]
print(class_names)

print("Model loaded successfully!")
print("Number of classes:", len(class_names))

activations = None
gradients = None

target_layer = model.layer4[-1]

def forward_hook(module, input, output): # tells What visual features the model detects in the image
    global activations
    activations = output

def backward_hook(module, grad_input, grad_output): #These gradients tell us how important each feature map is for the selected prediction.
    global gradients
    gradients = grad_output[0]

target_layer.register_forward_hook(forward_hook)
target_layer.register_full_backward_hook(backward_hook)

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

image_path = BASE_DIR / "PlantVillage" / "test" / "Tomato_Early_blight" / "0b494c44-8cd0-4491-bdfd-8a354209c3ae___RS_Erly.B 9561.JPG"

image = Image.open(image_path).convert("RGB")
input_tensor = preprocess(image).unsqueeze(0).to(device)
outputs = model(input_tensor)

predicted_idx = outputs.argmax(dim=1).item()
predicted_class = class_names[predicted_idx]

print("Predicted disease:", predicted_class)
model.zero_grad()

score = outputs[0, predicted_idx]
score.backward()
print("Activations shape:", activations.shape)
print("Gradients shape:", gradients.shape)
weights = gradients.mean(dim=(2, 3), keepdim=True)

cam = (weights * activations).sum(dim=1)

cam = F.relu(cam)

cam = cam.squeeze()

cam = cam - cam.min()

if cam.max() > 0:
    cam = cam / cam.max()


cam = cam - cam.min()
cam = cam / cam.max()
cam = F.interpolate(
    cam.unsqueeze(0).unsqueeze(0),
    size=(224, 224),
    mode="bilinear",
    align_corners=False
)

cam = cam.squeeze().detach().cpu().numpy()

heatmap = np.uint8(255 * cam)

heatmap = plt.cm.jet(heatmap)[:, :, :3]

heatmap = np.uint8(heatmap * 255)

original_image = image.resize((224, 224))
original_image = np.array(original_image)

overlay = np.uint8(
    0.6 * original_image + 0.4 * heatmap
)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(original_image)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(overlay)
plt.title(f"Grad-CAM: {predicted_class}")
plt.axis("off")

plt.tight_layout()

output_path = BASE_DIR / "visualizations" / "gradcam_tomato_early_blight.png"

plt.savefig(output_path)
plt.show()

print("Grad-CAM saved at:", output_path)