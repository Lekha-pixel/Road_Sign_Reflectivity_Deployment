
from pathlib import Path
import io
import os

import streamlit as st
import torch
from PIL import Image
from ultralytics import YOLO

from prometheus_client import Counter, Histogram, Gauge, start_http_server


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="RoadSight AI | Road Sign Reflectivity",
    page_icon="🚦",
    layout="wide"
)


# --------------------------------------------------
# 2. PROJECT PATHS AND MODEL
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("ROAD_SIGN_MODEL_PATH", str(BASE_DIR / "models" / "best.pt"))).expanduser()

# --------------------------------------------------
#  PROMETHEUS METRICS
# --------------------------------------------------

@st.cache_resource
def initialize_prometheus_metrics():

    inference_requests = Counter(
        "roadsight_inference_requests_total",
        "Total number of road sign inference requests"
    )

    inference_success = Counter(
        "roadsight_inference_success_total",
        "Total number of successful inference requests"
    )

    inference_failures = Counter(
        "roadsight_inference_failures_total",
        "Total number of failed inference requests"
    )

    inference_duration = Histogram(
        "roadsight_inference_duration_seconds",
        "Time taken by YOLO to perform inference"
    )

    detections_total = Counter(
        "roadsight_detections_total",
        "Total number of road sign detections",
        ["class_name"]
    )

    model_load_status = Gauge(
        "roadsight_model_load_status",
        "Model loading status: 1 for loaded, 0 for not loaded"
    )

    return (
        inference_requests,
        inference_success,
        inference_failures,
        inference_duration,
        detections_total,
        model_load_status
    )


(
    INFERENCE_REQUESTS,
    INFERENCE_SUCCESS,
    INFERENCE_FAILURES,
    INFERENCE_DURATION,
    DETECTIONS_TOTAL,
    MODEL_LOAD_STATUS
) = initialize_prometheus_metrics()


# --------------------------------------------------
# 3. LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    try:
        model = YOLO(str(MODEL_PATH))
        MODEL_LOAD_STATUS.set(1)
        return model

    except Exception:
        MODEL_LOAD_STATUS.set(0)
        raise

# --------------------------------------------------
#  PROMETHEUS METRICS SERVER
# --------------------------------------------------

@st.cache_resource
def start_metrics_server():
    start_http_server(int(os.environ.get("ROAD_SIGN_METRICS_PORT", "8000")))
    return True


start_metrics_server()


# --------------------------------------------------
# 4. CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>

.main {
    background-color: #f7f9fc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(120deg, #102a43, #176b87);
    padding: 30px;
    border-radius: 14px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 34px;
    margin-bottom: 8px;
}

.hero p {
    color: #e0f2fe;
    font-size: 16px;
}

.metric-card {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
    text-align: center;
}

.metric-value {
    font-size: 28px;
    font-weight: bold;
    color: #102a43;
}

.metric-label {
    color: #64748b;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 5. APPLICATION HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🚦 RoadSight AI</h1>
    <p>
        AI-powered road sign detection and visual reflectivity
        classification for proactive road safety.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 6. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("RoadSight AI")
    st.caption("Road Sign Reflectivity Detection")

    st.divider()

    st.subheader("About the Project")

    st.write(
        "This application uses a YOLO11s segmentation model "
        "to detect road signs and classify them as Reflective "
        "or Non-Reflective."
    )

    st.divider()



st.divider()

device_name = (
    torch.cuda.get_device_name(0)
    if torch.cuda.is_available()
    else "CPU"
)

st.write("**Inference device:**")
st.write(device_name)


# --------------------------------------------------
# 7. IMAGE UPLOAD
# --------------------------------------------------

st.subheader("Upload a Road Sign Image")

st.write(
    "Upload an image containing one or more road signs "
    "to perform detection and classification."
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)


# --------------------------------------------------
# 8. MODEL INFERENCE
# --------------------------------------------------

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

    except Exception:
        st.error(
            "Unable to open this image. Please upload a valid "
            "JPG, JPEG or PNG file."
        )
        st.stop()

    st.subheader("Uploaded Image")

    st.image(
        image,
        caption="Original Image",
        width="stretch"
    )

    if st.button("Detect Road Signs", type="primary"):

        INFERENCE_REQUESTS.inc()
        if not MODEL_PATH.exists():
            INFERENCE_FAILURES.inc()
            st.error(f"Model weights not found: {MODEL_PATH}")
            st.stop()

        try:
            with st.spinner("Detecting road signs..."):

                model = load_model()

                device = 0 if torch.cuda.is_available() else "cpu"

                with INFERENCE_DURATION.time():
                    results = model.predict(
                        source=image,
                        imgsz=640,
                        conf=0.50,
                        iou=0.7,
                        device=device,
                        retina_masks=True,
                        verbose=False
                    )

                result = results[0]

                INFERENCE_SUCCESS.inc()

        except Exception as e:
            INFERENCE_FAILURES.inc()
            st.error("An error occurred during road sign detection.")
            st.caption(f"Error details: {e}")
            st.stop()


        # --------------------------------------------------
        # 9. DISPLAY ANNOTATED IMAGE
        # --------------------------------------------------

        annotated_image = result.plot()

        # Convert BGR to RGB for correct display
        annotated_image = annotated_image[:, :, ::-1]

        st.divider()
        st.subheader("Detection Results")

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image,
                caption="Original Image",
                width="stretch"
            )

        with col2:
            st.image(
                annotated_image,
                caption="Detected Road Signs",
                width="stretch"
            )


        # --------------------------------------------------
        # 10. COUNT DETECTED CLASSES
        # --------------------------------------------------

        class_counts = {
            "Non-Reflective": 0,
            "Reflective": 0
        }

        detection_records = []

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())

                class_name = result.names[class_id]

                if class_name in class_counts:
                    class_counts[class_name] += 1
                    DETECTIONS_TOTAL.labels(class_name=class_name).inc()

                    detection_records.append({
                    "Class": class_name,
                    "Confidence": f"{confidence * 100:.2f}%"
                    })

        total_detections = sum(class_counts.values())


        # --------------------------------------------------
        # 11. DISPLAY METRICS
        # --------------------------------------------------

        st.divider()
        st.subheader("Detection Summary")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Total Signs Detected",
                total_detections
            )

        with col2:
            st.metric(
                "Reflective",
                class_counts["Reflective"]
            )

        with col3:
            st.metric(
                "Non-Reflective",
                class_counts["Non-Reflective"]
            )


        # --------------------------------------------------
        # 12. DETECTION DETAILS
        # --------------------------------------------------

        st.subheader("Individual Detection Details")

        if detection_records:

            st.dataframe(
                detection_records,
                width="stretch",
                hide_index=True
            )

        else:
            st.warning("No road signs were detected in this image.")


        # --------------------------------------------------
        # 13. DOWNLOAD ANNOTATED IMAGE
        # --------------------------------------------------

        annotated_pil = Image.fromarray(annotated_image)

        image_buffer = io.BytesIO()

        annotated_pil.save(
            image_buffer,
            format="PNG"
        )

        st.download_button(
            label="Download Annotated Image",
            data=image_buffer.getvalue(),
            file_name="roadsight_detection.png",
            mime="image/png"
        )


        # --------------------------------------------------
        # 14. PROJECT DISCLAIMER
        # --------------------------------------------------

        st.info(
            "Note: The model predicts visual Reflective and "
            "Non-Reflective classes based on its training data. "
            "It does not directly measure physical retroreflectivity."
        )


else:

    st.info("Upload a road sign image to begin detection.")

    st.markdown("""
    **Supported formats:** JPG, JPEG and PNG

    **Model:** YOLO11s-seg

    **Task:** Road sign detection and segmentation
    """)
