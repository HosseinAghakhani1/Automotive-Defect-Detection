import streamlit as st
import numpy as np
import cv2
import pickle

from pathlib import Path
from PIL import Image
from src.anomaly_detector import AnomalyDetector


st.set_page_config(
    page_title="Automotive Quality Control",
    page_icon="⚙️",
    layout="wide"
)

st.title("Automotive AI Defect Detection")

st.subheader(
    "Intelligent Industrial Quality Inspection"
)

st.sidebar.header("System Information")
st.sidebar.write("Model: ResNet18 + Patch KNN")
st.sidebar.write("Application: Automotive Inspection")
st.sidebar.write("Version: 1.0")


@st.cache_resource
def load_detector():

    model_path = Path("models/detector.pkl")

    detector = AnomalyDetector()

    with open(model_path, "rb") as file:
        model = pickle.load(file)

    detector.memory_bank = model["memory_bank"]
    detector.threshold = model["threshold"]

    detector.knn.fit(detector.memory_bank)

    return detector


uploaded_file = st.file_uploader(
    "Upload an automotive component image",
    type=["jpg", "jpeg", "png", "bmp"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Original Component")

        st.image(
            image,
            use_container_width=True
        )

    if st.button("Run AI Inspection"):

        if not Path("models/detector.pkl").exists():

            st.error(
                "Model not found. Train the model first."
            )

            st.stop()

        with st.spinner("Inspecting component..."):

            detector = load_detector()

            result = detector.predict(image)

            score = result["anomaly_score"]
            threshold = result["threshold"]

            heatmap = result["heatmap"]

            normalized = cv2.normalize(
                heatmap,
                None,
                0,
                255,
                cv2.NORM_MINMAX
            ).astype(np.uint8)

            colored = cv2.applyColorMap(
                normalized,
                cv2.COLORMAP_JET
            )

            colored = cv2.cvtColor(
                colored,
                cv2.COLOR_BGR2RGB
            )

            original = np.array(
                image.resize((256, 256))
            )

            overlay = cv2.addWeighted(
                original,
                0.6,
                colored,
                0.4,
                0
            )

        with col2:

            st.subheader("Anomaly Localization")

            st.image(
                overlay,
                use_container_width=True
            )

        st.divider()

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "Inspection Result",
            result["status"]
        )

        m2.metric(
            "Anomaly Score",
            f"{score:.4f}"
        )

        m3.metric(
            "Detection Threshold",
            f"{threshold:.4f}"
        )

        if result["defective"]:

            st.error(
                "FAIL: Potential defective component"
            )

        else:

            st.success(
                "PASS: No significant anomaly detected"
            )

        st.caption(
            "Heatmap colors represent relative anomaly "
            "intensity, not confirmed defect boundaries."
        )

st.divider()

st.caption(
    "Automotive AI Quality Control | "
    "Computer Vision and Deep Learning"
)

