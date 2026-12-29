
import streamlit as st
from PIL import Image

from inference import predict_image, generate_gradcam
from treatment import treatment


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: #F7F9F7;
}

.block-container {
    max-width: 1200px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

header {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

.hero {
    padding: 25px 0 28px 0;
    border-bottom: 1px solid #DCE5DC;
    margin-bottom: 30px;
}

.eyebrow {
    color: #53765B;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 12px;
}

.hero h1 {
    color: #203D2A;
    font-size: 36px;
    font-weight: 700;
    margin: 0;
    letter-spacing: -1px;
}

.hero p {
    color: #68766B;
    font-size: 15px;
    margin-top: 12px;
}

.section-heading {
    color: #294632;
    font-size: 21px;
    font-weight: 700;
    margin-bottom: 15px;
}

.panel {
    background: #FFFFFF;
    border: 1px solid #E1E8E1;
    border-radius: 12px;
    padding: 22px;
    margin-bottom: 18px;
}

.result-label {
    color: #77847A;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.result-value {
    color: #24452E;
    font-size: 25px;
    font-weight: 700;
    margin-top: 8px;
}

.recommendation-title {
    color: #294632;
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 9px;
}

.recommendation-text {
    color: #58675C;
    font-size: 14px;
    line-height: 1.7;
}

.small-note {
    color: #7A877C;
    font-size: 12px;
    line-height: 1.6;
}

.footer {
    border-top: 1px solid #DCE5DC;
    padding-top: 18px;
    margin-top: 35px;
    color: #7A877C;
    font-size: 12px;
    text-align: center;
}

div.stButton > button {
    background-color: #315B3C;
    color: white;
    border: none;
    border-radius: 8px;
    min-height: 45px;
    font-weight: 600;
    transition: 0.2s ease;
}

div.stButton > button:hover {
    background-color: #24472E;
    color: white;
    border: none;
}

div[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px dashed #A9BBAA;
    border-radius: 10px;
    padding: 12px;
}

div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E1E8E1;
    padding: 15px;
    border-radius: 10px;
}

.stProgress > div > div > div > div {
    background-color: #477A51;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="eyebrow">AI-powered agriculture</div>
    <h1>Plant Disease Detection</h1>
    <p>
        Intelligent leaf analysis using deep learning.
        Identify plant diseases and explore actionable recommendations.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.markdown(
    '<div class="section-heading">Image Analysis</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload a plant leaf image",
    type=["jpg", "jpeg", "png", "webp"],
    help="Upload a clear image of a plant leaf."
)


# --------------------------------------------------
# PROCESS UPLOADED IMAGE
# --------------------------------------------------

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        image_column, result_column = st.columns(
            [1.05, 0.95],
            gap="large"
        )

        # --------------------------------------------------
        # LEFT COLUMN: UPLOADED IMAGE
        # --------------------------------------------------

        with image_column:

            st.markdown(
                '<div class="section-heading">Uploaded Image</div>',
                unsafe_allow_html=True
            )

            st.image(
                image,
                use_container_width=True
            )

            st.caption(
                "Review the uploaded leaf image before analysis."
            )

        # --------------------------------------------------
        # RIGHT COLUMN: DIAGNOSIS
        # --------------------------------------------------

        with result_column:

            st.markdown(
                '<div class="section-heading">Diagnosis</div>',
                unsafe_allow_html=True
            )

            detect_button = st.button(
                "Analyze Image",
                use_container_width=True
            )

            if detect_button:

                try:

                    # PREDICTION

                    with st.spinner("Analyzing image..."):

                        disease, confidence = predict_image(image)

                    if confidence < 60:

                        st.warning(
                            "The prediction is uncertain. "
                            "Please upload a clearer leaf image."
                        )

                        st.metric(
                            "Prediction Confidence",
                            f"{confidence:.2f}%"
                        )

                    else:

                        disease_name = (
                            disease.replace("___", " ")
                            .replace("_", " ")
                        )

                        recommendation = treatment.get(
                            disease,
                            {}
                        )

                        # SUCCESS MESSAGE

                        st.success("Analysis completed")

                        # DISEASE RESULT

                        st.markdown(
                            f"""
                            <div class="panel">
                                <div class="result-label">
                                    Detected Condition
                                </div>
                                <div class="result-value">
                                    {disease_name}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        # CONFIDENCE

                        st.metric(
                            "Prediction Confidence",
                            f"{confidence:.2f}%"
                        )

                        st.progress(
                            min(max(confidence / 100, 0.0), 1.0)
                        )

                        # FERTILIZER RECOMMENDATION

                        st.markdown(
                            '<div class="panel">'
                            '<div class="recommendation-title">'
                            'Fertilizer Recommendation'
                            '</div>'
                            '<div class="recommendation-text">'
                            + recommendation.get(
                                "fertilizer",
                                "Recommendation not available."
                            )
                            + '</div></div>',
                            unsafe_allow_html=True
                        )

                        # RECOMMENDED ACTION

                        st.markdown(
                            '<div class="panel">'
                            '<div class="recommendation-title">'
                            'Recommended Action'
                            '</div>'
                            '<div class="recommendation-text">'
                            + recommendation.get(
                                "action",
                                "Please consult an agricultural expert."
                            )
                            + '</div></div>',
                            unsafe_allow_html=True
                        )

                except Exception as e:

                    st.error(
                        f"Unable to complete analysis: {e}"
                    )

        # --------------------------------------------------
        # LEFT COLUMN: GRAD-CAM BELOW UPLOADED IMAGE
        # --------------------------------------------------

        if detect_button and confidence >= 60:

            with image_column:

                st.markdown(
                    '<div class="section-heading">Model Explainability</div>',
                    unsafe_allow_html=True
                )

                try:

                    with st.spinner(
                        "Generating visual explanation..."
                    ):

                        gradcam_image = generate_gradcam(image)

                    st.image(
                        gradcam_image,
                        caption="Grad-CAM visualization",
                        use_container_width=True
                    )

                    st.markdown(
                        """
                        <p class="small-note">
                        Highlighted regions indicate areas that influenced
                        the model's prediction. This visualization explains
                        model behaviour and does not guarantee diagnostic
                        correctness.
                        </p>
                        """,
                        unsafe_allow_html=True
                    )

                except Exception as e:

                    st.error(
                        f"Grad-CAM generation failed: {e}"
                    )

    except Exception as e:

        st.error(
            f"Unable to process the uploaded image: {e}"
        )

else:

    st.info(
        "Upload a plant leaf image to begin disease analysis."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    Plant Disease Detection System |
    Powered by ResNet50 Deep Learning
</div>
""", unsafe_allow_html=True)
