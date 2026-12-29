# 🌱 Automated Plant Disease Detection Using Deep Learning

An AI-powered plant disease detection application that identifies plant diseases from leaf images using **ResNet50 Transfer Learning**. The application provides disease predictions, confidence scores, fertilizer recommendations, recommended actions, and Grad-CAM visualizations.

\<p align="center">   \<a href="[https://automated-plant-disease-detection-app.streamlit.app/](https://automated-plant-disease-detection-app.streamlit.app/)">     \<img src="[https://img.shields.io/badge/Live%20Demo-Streamlit-red?style=for-the-badge&logo=streamlit](https://img.shields.io/badge/Live%20Demo-Streamlit-red?style=for-the-badge\&logo=streamlit)" alt="Live Demo">   \</a>   \<a href="[https://github.com/shiwangiedulearn-jpg/Automated-Plant-Disease-Detection](https://github.com/shiwangiedulearn-jpg/Automated-Plant-Disease-Detection)">     \<img src="[https://img.shields.io/badge/GitHub-Repository-black?style=for-the-badge&logo=github](https://img.shields.io/badge/GitHub-Repository-black?style=for-the-badge\&logo=github)" alt="GitHub">   \</a> \</p>

## 🚀 Live Application

**Try the application here:**

[https://automated-plant-disease-detection-app.streamlit.app/](https://automated-plant-disease-detection-app.streamlit.app/)

Upload a plant leaf image and get an AI-based disease prediction with recommendations and visual explanations.

---

## ✨ Features

- **Plant Disease Classification:** Identifies diseases across 15 plant disease and healthy-leaf categories.
- **ResNet50 Transfer Learning:** Uses a pretrained ResNet50 architecture adapted for multi-class classification.
- **Confidence Score:** Displays the model's prediction confidence.
- **Fertilizer Recommendations:** Provides general fertilizer recommendations based on the predicted class.
- **Treatment Recommendations:** Displays suggested actions for detected plant diseases.
- **Grad-CAM Visualization:** Highlights image regions that contributed to the model's prediction.
- **Interactive Web Interface:** Built using Streamlit for easy image uploading and result visualization.
- **Cloud Deployment:** Accessible through Streamlit Community Cloud.

---

## 🧠 Model Architecture

The project uses **ResNet50**, a deep convolutional neural network pretrained on ImageNet.

Transfer learning is applied by:

1. Loading pretrained ResNet50 weights.
2. Freezing the pretrained feature extraction layers.
3. Replacing the final fully connected layer with a classifier for 15 classes.
4. Training the classification layer on the PlantVillage dataset.

**Model Details:**

| Parameter         | Details            |
| ----------------- | ------------------ |
| Architecture      | ResNet50           |
| Learning Approach | Transfer Learning  |
| Framework         | PyTorch            |
| Input Image Size  | 224 × 224          |
| Number of Classes | 15                 |
| Optimizer         | Adam               |
| Learning Rate     | 0.001              |
| Loss Function     | Cross Entropy Loss |
| Training Epochs   | 5                  |
| Batch Size        | 32                 |

---

## 📊 Dataset

The project uses a selected subset of the **PlantVillage dataset**, containing 15 classes.

**Dataset Statistics:**

| Parameter         |  Count |
| ----------------- | -----: |
| Total Images      | 20,638 |
| Training Images   | 14,440 |
| Validation Images |  3,089 |
| Testing Images    |  3,109 |
| Total Classes     |     15 |

### Dataset Split

- Training: 70%
- Validation: 15%
- Testing: 15%

### Supported Classes

**Pepper**

- Bacterial Spot
- Healthy

**Potato**

- Early Blight
- Late Blight
- Healthy

**Tomato**

- Bacterial Spot
- Early Blight
- Late Blight
- Leaf Mold
- Septoria Leaf Spot
- Spider Mites
- Target Spot
- Yellow Leaf Curl Virus
- Mosaic Virus
- Healthy

---

## 📈 Model Performance

The trained ResNet50 model achieved approximately **95% test accuracy** on the held-out test dataset.

| Metric            | Result |
| ----------------- | -----: |
| Test Accuracy     |  \~95% |
| Macro F1-Score    | \~0.94 |
| Weighted F1-Score | \~0.95 |

Evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

Performance values are based on the project's test evaluation and may differ from predictions on new images.

---

## 🔍 Explainable AI – Grad-CAM

The application integrates **Gradient-weighted Class Activation Mapping (Grad-CAM)** to improve model interpretability.

Grad-CAM generates a heatmap showing which image regions contributed most to the model's prediction.

This helps visualize the areas influencing the classification result.

Note: Grad-CAM provides a visual explanation of model behaviour, not proof of correct disease diagnosis.

---

## 🛠️ Technology Stack

| Category             | Technologies              |
| -------------------- | ------------------------- |
| Programming Language | Python                    |
| Deep Learning        | PyTorch                   |
| Model Architecture   | ResNet50                  |
| Image Processing     | Pillow, NumPy             |
| Explainable AI       | Grad-CAM                  |
| Frontend             | Streamlit                 |
| Data Processing      | NumPy, torchvision        |
| Deployment           | Streamlit Community Cloud |
| Version Control      | Git, GitHub               |

---

## 📁 Project Structure

```text
Automated-Plant-Disease-Detection/
│
├── PlantVillage/
│   ├── raw/
│   ├── train/
│   ├── val/
│   └── test/
│
├── deployment_api/
│   ├── api.py
│   ├── treatment.py
│   └── requirements.txt
│
├── models/
│   └── resnet50_best.pth
│
├── training/
│   ├── split_dataset.py
│   ├── preprocessing.py
│   ├── train.py
│   └── gradcam.py
│
├── visualizations/
│
├── app.py
├── inference.py
├── treatment.py
├── requirements.txt
├── runtime.txt
├── training_history.csv
└── README.md
```

---

## ⚙️ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/shiwangiedulearn-jpg/Automated-Plant-Disease-Detection.git

cd Automated-Plant-Disease-Detection
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Open the local application at:

```text
http://localhost:8501
```

---

## 🌐 Deployment

The application is deployed using **Streamlit Community Cloud**.

Live URL:

[https://automated-plant-disease-detection-app.streamlit.app/](https://automated-plant-disease-detection-app.streamlit.app/)

The Streamlit application directly loads the trained ResNet50 model and performs inference without requiring a separately hosted FastAPI backend.

---

## ⚠️ Limitations

- Predictions depend on image quality and dataset coverage.
- The model is trained on a selected PlantVillage dataset and may not generalize to every real-world field condition.
- Confidence scores are not guarantees of prediction correctness.
- Fertilizer and treatment recommendations are general guidance and should be verified with agricultural experts.
- The application is intended as a decision-support tool, not a replacement for professional plant disease diagnosis.

---

## 🔮 Future Improvements

- Expand the dataset with more plant species and disease categories.
- Improve performance on underrepresented classes.
- Fine-tune additional ResNet50 layers.
- Improve confidence calibration.
- Add multilingual support.
- Integrate more detailed agricultural recommendations.
- Explore mobile application integration.

---

## 👩‍💻 Author

**Shiwangi**

B.Tech – Computer Science and Engineering

### Connect

- GitHub: [https://github.com/shiwangiedulearn-jpg](https://github.com/shiwangiedulearn-jpg)

---

## 📄 License

This project is intended for educational and research purposes. Add an appropriate open-source license before permitting reuse and redistribution.
