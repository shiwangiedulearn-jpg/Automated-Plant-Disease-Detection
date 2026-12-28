
import streamlit as st
import requests
from PIL import Image
import io

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌱",
    layout="wide"
)

# ---------------- API CONFIGURATION ----------------

API_URL = "http://127.0.0.1:8000/predict"
GRADCAM_URL = "http://127.0.0.1:8000/gradcam"

# ---------------- APPLICATION TITLE ----------------

st.title("🌱 Plant Disease Detection System")

st.write(
    "Upload a plant leaf image to detect diseases using "
    "our ResNet50 deep learning model."
)

st.divider()

# ---------------- IMAGE UPLOAD ----------------

uploaded_file = st.file_uploader(
    "Upload a plant leaf image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Uploaded Leaf Image")
            st.image(image, use_container_width=True)

        with col2:
            st.subheader("Disease Detection")

            if st.button("🔍 Detect Disease", use_container_width=True):

                # Convert image into bytes
                image_bytes = io.BytesIO()
                image.save(image_bytes, format="JPEG")
                image_bytes.seek(0)

                files = {
                    "file": (
                        "leaf.jpg",
                        image_bytes.getvalue(),
                        "image/jpeg"
                    )
                }

                try:
                    # ---------------- DISEASE PREDICTION ----------------

                    with st.spinner("Analyzing leaf image..."):

                        response = requests.post(
                            API_URL,
                            files=files,
                            timeout=120
                        )

                        response.raise_for_status()
                        result = response.json()

                    if result.get("status") == "success":

                        st.success("Disease Detection Successful!")

                        st.markdown("### 🌿 Prediction Results")

                        st.write(
                            "**Detected Disease:**",
                            result["disease"]
                        )

                        confidence = float(result["confidence"])

                        st.metric(
                            "Model Confidence",
                            f"{confidence:.2f}%"
                        )

                        st.progress(
                            min(max(confidence / 100, 0.0), 1.0)
                        )

                        st.divider()

                        # ---------------- RECOMMENDATIONS ----------------

                        st.markdown("### 🧪 Fertilizer Recommendation")

                        st.info(
                            result.get(
                                "fertilizer",
                                "Recommendation not available."
                            )
                        )

                        st.markdown("### 💡 Recommended Action")

                        st.write(
                            result.get(
                                "action",
                                "Please consult an agricultural expert."
                            )
                        )

                        st.divider()

                        # ---------------- GRAD-CAM ----------------

                        st.subheader("🔬 Grad-CAM Visualization")

                        with st.spinner("Generating Grad-CAM heatmap..."):

                            gradcam_buffer = io.BytesIO()
                            image.save(
                                gradcam_buffer,
                                format="JPEG"
                            )
                            gradcam_buffer.seek(0)

                            gradcam_files = {
                                "file": (
                                    "leaf.jpg",
                                    gradcam_buffer.getvalue(),
                                    "image/jpeg"
                                )
                            }

                            gradcam_response = requests.post(
                                GRADCAM_URL,
                                files=gradcam_files,
                                timeout=120
                            )

                            gradcam_response.raise_for_status()

                            gradcam_image = Image.open(
                                io.BytesIO(gradcam_response.content)
                            ).convert("RGB")

                        st.image(
                            gradcam_image,
                            caption="Grad-CAM: Areas influencing the model prediction",
                            use_container_width=True
                        )

                        st.caption(
                            "The highlighted regions show image areas "
                            "that contributed to the model's prediction. "
                            "This visualization does not guarantee "
                            "diagnostic correctness."
                        )

                    else:
                        st.warning(
                            result.get(
                                "message",
                                "Unable to detect the disease."
                            )
                        )

                        if "confidence" in result:
                            st.write(
                                f"Confidence: {result['confidence']}%"
                            )

                except requests.exceptions.ConnectionError:
                    st.error(
                        "Cannot connect to FastAPI. "
                        "Please start your backend server."
                    )

                except requests.exceptions.Timeout:
                    st.error("The prediction request timed out.")

                except requests.exceptions.RequestException as e:
                    st.error(f"API Error: {e}")

                except Exception as e:
                    st.error(f"Something went wrong: {e}")

    except Exception as e:
        st.error(f"Unable to read uploaded image: {e}")

else:
    st.info("Please upload a plant leaf image to get started.")

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Powered by ResNet50 | Plant Disease Detection System"
)