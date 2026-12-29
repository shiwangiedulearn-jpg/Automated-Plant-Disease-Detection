
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import models, transforms
from PIL import Image
from pathlib import Path
import numpy as np

# ---------------- CONFIGURATION ----------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "resnet50_best.pth"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(1)

# ---------------- LOAD MODEL ----------------

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model = models.resnet50(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    15
)

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(device)
model.eval()

class_names = checkpoint["classes"]

# ---------------- PREPROCESSING ----------------

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ---------------- PREDICTION ----------------

def predict_image(image):

    image = image.convert("RGB")

    input_tensor = preprocess(image).unsqueeze(0).to(device)

    with torch.inference_mode():

        outputs = model(input_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_idx = torch.max(
            probabilities,
            dim=1
        )

    predicted_class = class_names[predicted_idx.item()]

    confidence_score = confidence.item() * 100

    return predicted_class, confidence_score


# ---------------- GRAD-CAM ----------------

def generate_gradcam(image):

    image = image.convert("RGB")

    activations = []
    gradients = []

    target_layer = model.layer4[-1]

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    forward_handle = target_layer.register_forward_hook(
        forward_hook
    )

    backward_handle = target_layer.register_full_backward_hook(
        backward_hook
    )

    try:

        input_tensor = preprocess(image).unsqueeze(0).to(device)

        model.zero_grad(set_to_none=True)

        with torch.enable_grad():

            outputs = model(input_tensor)

            predicted_idx = outputs.argmax(dim=1).item()

            score = outputs[0, predicted_idx]

            score.backward()

        weights = gradients[0].mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (weights * activations[0]).sum(dim=1)

        cam = F.relu(cam)

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().detach().cpu().numpy()

        cam = (
            cam - cam.min()
        ) / (
            cam.max() - cam.min() + 1e-8
        )

        # Generate Jet-style heatmap without Matplotlib

        r = np.clip(1.5 - np.abs(4 * cam - 3), 0, 1)

        g = np.clip(1.5 - np.abs(4 * cam - 2), 0, 1)

        b = np.clip(1.5 - np.abs(4 * cam - 1), 0, 1)

        heatmap = np.stack([r, g, b], axis=-1)

        heatmap = (heatmap * 255).astype(np.uint8)

        original = image.resize((224, 224))

        heatmap_image = Image.fromarray(heatmap)

        overlay = Image.blend(
            original,
            heatmap_image,
            alpha=0.4
        )

        return overlay

    finally:

        forward_handle.remove()

        backward_handle.remove()
