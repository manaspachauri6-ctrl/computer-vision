import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image
from ultralytics import YOLO
from datetime import datetime
import io

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Manufacturing Vision AI",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = "yolov8n.pt"

# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #f0f9ff,
        #eef2ff,
        #f5f3ff
    );
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #172554,
        #4338ca,
        #6d28d9
    );
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    color: #312e81;
    font-size: 36px;
    font-weight: 800;
}

.sub-title {
    color: #64748b;
    font-size: 16px;
}

.result-card {
    background: linear-gradient(
        110deg,
        #2563eb,
        #7c3aed,
        #db2777
    );
    padding: 25px;
    border-radius: 18px;
    color: white;
    text-align: center;
}

.result-card h1 {
    color: white !important;
    font-size: 40px;
}

div.stButton > button,
div.stDownloadButton > button {
    background: linear-gradient(
        90deg,
        #2563eb,
        #9333ea
    );
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 42px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. SESSION STATE
# =====================================================

if "inspection_history" not in st.session_state:
    st.session_state.inspection_history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# =====================================================
# 4. LOAD YOLO MODEL
# =====================================================

@st.cache_resource(show_spinner="Loading Computer Vision AI model...")
def load_model():
    return YOLO(MODEL_PATH)


# =====================================================
# 5. IMAGE PREPROCESSING
# =====================================================

def preprocess_image(image):

    image_array = np.array(image.convert("RGB"))

    # Convert RGB to BGR for OpenCV
    image_bgr = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2BGR
    )

    # Resize only if image is very large
    height, width = image_bgr.shape[:2]

    if max(height, width) > 1600:

        scale = 1600 / max(height, width)

        new_width = int(width * scale)
        new_height = int(height * scale)

        image_bgr = cv2.resize(
            image_bgr,
            (new_width, new_height)
        )

    return image_bgr


# =====================================================
# 6. IMAGE QUALITY CHECK
# =====================================================

def check_image_quality(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    brightness = float(np.mean(gray))

    sharpness = float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    )

    return brightness, sharpness


# =====================================================
# 7. PRODUCT DETECTION AND COUNTING
# =====================================================

def detect_products(
    model,
    image,
    confidence,
    selected_classes,
    min_area
):

    results = model.predict(
        source=image,
        conf=confidence,
        verbose=False
    )

    result = results[0]

    annotated_image = result.plot()

    detected_records = []

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls[0].item())

            class_name = model.names[class_id]

            score = float(box.conf[0].item())

            if (
                selected_classes
                and class_name not in selected_classes
            ):
                continue

            x1, y1, x2, y2 = (
                box.xyxy[0].cpu().numpy()
            )

            width = max(0, x2 - x1)
            height = max(0, y2 - y1)

            area = width * height

            # Rule-based inspection flag
            if area < min_area:
                inspection_status = "Review Required"
                reason = "Object area below selected limit"

            else:
                inspection_status = "Passed Visual Rules"
                reason = "No configured rule was triggered"

            detected_records.append({

                "Product": class_name,

                "Confidence": round(score * 100, 2),

                "Width (px)": round(float(width), 2),

                "Height (px)": round(float(height), 2),

                "Area (px)": round(float(area), 2),

                "Inspection Status": inspection_status,

                "Reason": reason

            })

    # Convert BGR annotation to RGB
    annotated_image = cv2.cvtColor(
        annotated_image,
        cv2.COLOR_BGR2RGB
    )

    records = pd.DataFrame(detected_records)

    return annotated_image, records


# =====================================================
# 8. INSPECTION SUMMARY
# =====================================================

def calculate_summary(records):

    total = len(records)

    if total == 0:

        return {
            "Total": 0,
            "Passed": 0,
            "Review": 0,
            "Acceptance": 0
        }

    passed = int(
        (
            records["Inspection Status"]
            == "Passed Visual Rules"
        ).sum()
    )

    review = total - passed

    acceptance = (passed / total) * 100

    return {

        "Total": total,

        "Passed": passed,

        "Review": review,

        "Acceptance": acceptance

    }


# =====================================================
# 9. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown("## 🏭 Manufacturing Vision AI")

    st.caption("Smart Factory Inspection System")

    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "📊 Dashboard",
            "🔍 Product Inspection"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("### About Project")

    st.write(
        "AI-based product detection, quantity counting "
        "and rule-based visual inspection."
    )

    st.caption(
        "Python | OpenCV | YOLO | Streamlit"
    )


# =====================================================
# 10. HOME PAGE
# =====================================================

if page == "🏠 Home":

    st.markdown(
        '<p class="main-title">🏭 Manufacturing Vision AI</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="sub-title">'
        'Computer Vision Based Product Quantity Counting '
        'and Quality Inspection System'
        '</p>',
        unsafe_allow_html=True
    )

    st.markdown("### Welcome to Manufacturing Vision AI")

    st.write(
        """
        This application uses Computer Vision and YOLO
        object detection to identify objects in manufacturing
        images, count detected objects and perform basic
        rule-based visual inspection.
        """
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("AI Technology", "YOLO")

    c2.metric("Image Processing", "OpenCV")

    c3.metric("Project Type", "Computer Vision")

    st.markdown("### 🚀 Project Workflow")

    st.markdown("""
    1. Upload manufacturing product image.
    2. Read image using OpenCV.
    3. Preprocess the image.
    4. Detect products using YOLO.
    5. Count the detected products.
    6. Apply visual inspection rules.
    7. Display accepted and review-required products.
    8. Generate charts and inspection reports.
    """)

    st.info(
        "Open Product Inspection from the sidebar "
        "to start inspecting an image."
    )

    st.markdown("### 🧠 Technologies Used")

    st.write(
        "Python, Streamlit, OpenCV, YOLO, NumPy, "
        "Pandas, Matplotlib and Pillow."
    )


# =====================================================
# 11. DASHBOARD PAGE
# =====================================================

elif page == "📊 Dashboard":

    st.markdown(
        '<p class="main-title">📊 Production Dashboard</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="sub-title">'
        'Manufacturing product detection and inspection analytics'
        '</p>',
        unsafe_allow_html=True
    )

    history = st.session_state.inspection_history

    if len(history) == 0:

        st.info(
            "No inspection records available. "
            "Upload an image from Product Inspection first."
        )

    else:

        history_df = pd.DataFrame(history)

        total_products = int(
            history_df["Total Products"].sum()
        )

        total_passed = int(
            history_df["Passed"].sum()
        )

        total_review = int(
            history_df["Review Required"].sum()
        )

        acceptance = (
            total_passed / total_products * 100
            if total_products > 0 else 0
        )

        # METRICS

        a, b, c, d = st.columns(4)

        a.metric(
            "Total Detected",
            f"{total_products:,}"
        )

        b.metric(
            "Passed Rules",
            f"{total_passed:,}"
        )

        c.metric(
            "Review Required",
            f"{total_review:,}"
        )

        d.metric(
            "Acceptance Rate",
            f"{acceptance:.1f}%"
        )

        # PIE CHART

        st.markdown("### 📊 Inspection Results")

        fig, ax = plt.subplots(figsize=(7, 5))

        if total_products > 0:

            ax.pie(
                [total_passed, total_review],
                labels=[
                    "Passed Visual Rules",
                    "Review Required"
                ],
                autopct="%1.1f%%",
                startangle=90
            )

            ax.set_title("Product Inspection Distribution")

            st.pyplot(fig)

        plt.close(fig)

        # BAR CHART

        st.markdown("### 📈 Inspection History")

        chart_data = history_df[
            [
                "Passed",
                "Review Required"
            ]
        ]

        st.bar_chart(chart_data)

        # HISTORY TABLE

        st.markdown("### 📋 Inspection Records")

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download Inspection Report",
            data=csv_data,
            file_name="manufacturing_inspection_report.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Clear Dashboard History"):

            st.session_state.inspection_history = []

            st.rerun()


# =====================================================
# 12. PRODUCT INSPECTION PAGE
# =====================================================

elif page == "🔍 Product Inspection":

    st.markdown(
        '<p class="main-title">🔍 Product Inspection</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="sub-title">'
        'Upload an image to detect, count and inspect products'
        '</p>',
        unsafe_allow_html=True
    )

    st.markdown("### 📤 Upload Manufacturing Image")

    uploaded_file = st.file_uploader(
        "Choose product image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        original_image = Image.open(uploaded_file).convert("RGB")

        st.image(
            original_image,
            caption="Uploaded Manufacturing Image",
            use_container_width=True
        )

        st.markdown("### ⚙️ Detection Settings")

        col1, col2 = st.columns(2)

        with col1:

            confidence = st.slider(
                "Detection Confidence",
                min_value=0.10,
                max_value=0.95,
                value=0.40,
                step=0.05
            )

            min_area = st.slider(
                "Minimum Object Area (pixels)",
                min_value=0,
                max_value=10000,
                value=500,
                step=100
            )

        with col2:

            model = load_model()

            all_classes = list(model.names.values())

            selected_classes = st.multiselect(
                "Select Product/Object Classes",
                options=all_classes,
                default=[]
            )

            st.caption(
                "Leave empty to detect all supported classes."
            )

        st.markdown("---")

        if st.button(
            "🚀 Start Product Detection & Inspection",
            use_container_width=True
        ):

            try:

                model = load_model()

                processed_image = preprocess_image(
                    original_image
                )

                with st.spinner(
                    "AI is detecting and inspecting products..."
                ):

                    annotated_image, records = detect_products(
                        model,
                        processed_image,
                        confidence,
                        selected_classes,
                        min_area
                    )

                    brightness, sharpness = check_image_quality(
                        processed_image
                    )

                    summary = calculate_summary(records)

                st.session_state.last_result = {

                    "image": annotated_image,

                    "records": records,

                    "summary": summary,

                    "brightness": brightness,

                    "sharpness": sharpness

                }

                # SAVE HISTORY

                st.session_state.inspection_history.append({

                    "Date": datetime.now().strftime(
                        "%d-%m-%Y %H:%M:%S"
                    ),

                    "Total Products": summary["Total"],

                    "Passed": summary["Passed"],

                    "Review Required": summary["Review"],

                    "Acceptance Rate": round(
                        summary["Acceptance"], 2
                    )

                })

            except Exception as error:

                st.error(
                    "Image processing failed."
                )

                st.exception(error)

    # =================================================
    # DISPLAY INSPECTION RESULT
    # =================================================

    if st.session_state.last_result is not None:

        result = st.session_state.last_result

        summary = result["summary"]

        records = result["records"]

        st.markdown("---")

        st.markdown("### 🎯 Detection Result")

        st.image(
            result["image"],
            caption="YOLO Product Detection",
            use_container_width=True
        )

        # SUMMARY CARDS

        a, b, c, d = st.columns(4)

        a.metric(
            "Total Products",
            summary["Total"]
        )

        b.metric(
            "Passed Rules",
            summary["Passed"]
        )

        c.metric(
            "Review Required",
            summary["Review"]
        )

        d.metric(
            "Acceptance Rate",
            f'{summary["Acceptance"]:.1f}%'
        )

        # RESULT MESSAGE

        if summary["Total"] == 0:

            st.warning(
                "No objects were detected. Try another image "
                "or adjust the confidence threshold."
            )

        elif summary["Review"] > 0:

            st.warning(
                "Some objects triggered the configured "
                "visual inspection rules. Manual review is recommended."
            )

        else:

            st.success(
                "All detected objects passed the configured "
                "visual inspection rules."
            )

        # IMAGE QUALITY

        st.markdown("### 🖼️ Image Quality Information")

        q1, q2 = st.columns(2)

        q1.metric(
            "Average Brightness",
            f'{result["brightness"]:.2f}'
        )

        q2.metric(
            "Sharpness Score",
            f'{result["sharpness"]:.2f}'
        )

        # PRODUCT TABLE

        st.markdown("### 📋 Detected Product Details")

        if len(records) > 0:

            st.dataframe(
                records,
                use_container_width=True,
                hide_index=True
            )

            # PRODUCT COUNT

            st.markdown("### 📦 Product Quantity by Class")

            product_counts = (
                records["Product"]
                .value_counts()
            )

            st.bar_chart(product_counts)

            # DOWNLOAD CSV

            csv_data = records.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "⬇️ Download Product Inspection CSV",
                data=csv_data,
                file_name="product_inspection.csv",
                mime="text/csv"
            )

        else:

            st.info(
                "No product records are available."
            )

        st.info(
            "Important: YOLO uses a pretrained general-object "
            "detection model. It does not know every factory product. "
            "The pass/review result is based only on the selected "
            "bounding-box area rule. It does not establish actual "
            "manufacturing quality or detect scratches, cracks, "
            "or internal defects."
        )


# =====================================================
# 13. FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Manufacturing Vision AI | Computer Vision Project | "
    "Python + OpenCV + YOLO + Streamlit"
)
