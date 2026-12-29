

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from PIL import Image, UnidentifiedImageError
from pathlib import Path
import sys
import io

# Add ai-model directory to Python path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

# Import project modules AFTER updating Python path
from inference import predict_image, generate_gradcam
from treatment import treatment


app = FastAPI(
    title="Plant Disease Detection API",
    description="Plant disease classification using ResNet50",
    version="1.0"
)

CONFIDENCE_THRESHOLD = 60.0


@app.get("/")
def home():
    return {
        "message": "Plant Disease API Running",
        "model": "ResNet50",
        "classes": 15
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Validate uploaded file type
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg", "image/webp"]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file."
        )

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        image = Image.open(io.BytesIO(contents)).convert("RGB")

    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    # Predict using ResNet50
    disease, confidence = predict_image(image)

    # Check prediction confidence
    if confidence < CONFIDENCE_THRESHOLD:
        return {
            "status": "error",
            "message": "Unclear prediction. Please upload a clearer leaf image.",
            "confidence": round(confidence, 2)
        }

    # Format disease name
    disease_name = disease.replace("___", " ").replace("_", " ")

    # Prepare response
    response = {
        "status": "success",
        "disease": disease_name,
        "confidence": round(confidence, 2)
    }

    # Add treatment recommendations
    if disease in treatment:
        response["fertilizer"] = treatment[disease]["fertilizer"]
        response["action"] = treatment[disease]["action"]
    else:
        response["fertilizer"] = "Recommendation not available."
        response["action"] = "Please consult an agricultural expert."

    return response


@app.post("/gradcam")
async def gradcam(file: UploadFile = File(...)):

    contents = await file.read()

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )

    result_image = generate_gradcam(image)

    image_buffer = io.BytesIO()
    result_image.save(image_buffer, format="PNG")
    image_buffer.seek(0)

    return StreamingResponse(
        image_buffer,
        media_type="image/png"
    )
