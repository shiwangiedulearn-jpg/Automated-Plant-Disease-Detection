
import streamlit as st
from PIL import Image
import io

from inference import predict_image, generate_gradcam
from treatment import treatment

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌱",
    layout="wide"
)

# ---------------- TITLE ----------------

st.title("🌱 Plant Disease Detection System")

st.write(
    "Upload a plant leaf image to detect diseases "
    "using our ResNet50 deep learning model."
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

                try:
                    with st.spinner("Analyzing leaf image..."):

                        disease, confidence = predict_image(image)

                    if confidence < 60:
                        st.warning(
                            "Unclear prediction. Please upload "
                            "a clearer leaf image."
                        )
                        st.metric("Confidence", f"{confidence:.2f}%")

                    else:
                        st.success("Disease Detection Successful!")

                        st.markdown("### 🌿 Prediction Results")

                        disease_name = (
                            disease.replace("___", " ")
                            .replace("_", " ")
                        )

                        st.write("**Detected Disease:**", disease_name)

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

                        recommendation = treatment.get(disease, {})

                        st.info(
                            recommendation.get(
                                "fertilizer",
                                "Recommendation not available."
                            )
                        )

                        st.markdown("### 💡 Recommended Action")

                        st.write(
                            recommendation.get(
                                "action",
                                "Please consult an agricultural expert."
                            )
                        )

                        st.divider()

                        # ---------------- GRAD-CAM ----------------

                        st.subheader("🔬 Grad-CAM Visualization")

                        with st.spinner("Generating Grad-CAM heatmap..."):

                            gradcam_image = generate_gradcam(image)

                        st.image(
                            gradcam_image,
                            caption="Grad-CAM: Areas influencing the prediction",
                            use_container_width=True
                        )

                        st.caption(
                            "Highlighted regions show image areas "
                            "that contributed to the model prediction. "
                            "This visualization does not guarantee "
                            "diagnostic correctness."
                        )

                except Exception as e:
                    st.error(f"Prediction failed: {e}")

    except Exception as e:
        st.error(f"Unable to read uploaded image: {e}")

else:
    st.info("Please upload a plant leaf image to get started.")

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Powered by ResNet50 | Plant Disease Detection System"
)
