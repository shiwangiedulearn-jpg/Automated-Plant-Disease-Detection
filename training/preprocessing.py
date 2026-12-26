from pathlib import Path
from PIL import Image
from torchvision import transforms

BASE_DIR= Path(__file__).parent.parent
image_path= (BASE_DIR / "PlantVillage" / "train" / "Pepper__bell___Bacterial_spot" / "0a4c007d-41ab-4659-99cb-8a4ae4d07a55___NREC_B.Spot 1954.JPG" )
opened_image= Image.open(image_path)
resize_transform= transforms.Resize((224,224))
resized_image= resize_transform(opened_image)
print("Original size:", opened_image.size)
print("Resized size:", resized_image.size)
tensor_transform= transforms.ToTensor()
image_tensor= tensor_transform(resized_image)
print("Tensor shape ", image_tensor.shape)
print("Data type: ",image_tensor.dtype)
print("Minimum value: ", image_tensor.min())
print("maximum value: ",image_tensor.max())
tensor_normalize= transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)
image_normalize= tensor_normalize(image_tensor)
print("Shape: ", image_normalize.shape)
print("min value: ", image_normalize.min())
print("max value: ", image_normalize.max())
opened_image= Image.open(image_path)
transform_compose =transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
     mean=[0.485, 0.456, 0.406],
     std=[0.229, 0.224, 0.225]
     )
])
image_transform= transform_compose(opened_image)
print("Shape: ", image_transform.shape)
print("Data type: ", image_transform.dtype)
print("Min: ",image_transform.min())
print("Max: ",image_transform.max())
