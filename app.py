
import os
import io
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from datetime import datetime
from openai import OpenAI

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
    HAS_CLICK = True
except ImportError:
    HAS_CLICK = False


# =====================================================
# 1. APP CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AgriPheno Pro | Research Edition",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {
    background:
    radial-gradient(circle at 10% 0%, #123326 0%, transparent 35%),
    linear-gradient(135deg,#07110e,#0b1420 65%,#080d14);
    color: #ecfdf5;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#0b1c16,#101827);
    border-right: 1px solid #24503e;
}
h1,h2,h3 {color:#34d399 !important;}
.hero {
    padding: 25px;
    border-radius: 18px;
    background: linear-gradient(120deg,
    rgba(16,185,129,.20),rgba(14,116,144,.12));
    border: 1px solid rgba(52,211,153,.35);
    margin-bottom: 20px;
}
div[data-testid="stMetric"] {
    background: rgba(16,35,30,.85);
    border: 1px solid rgba(52,211,153,.2);
    padding: 15px;
    border-radius: 14px;
}
.stButton button {
    border-radius: 10px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 2. API CONFIGURATION
# =====================================================

api_key = os.getenv("GROQ_API_KEY", "")

try:
    api_key = st.secrets.get("GROQ_API_KEY", api_key)
except Exception:
    pass

client = (
    OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1"
    ) if api_key else None
)


# =====================================================
# 3. SESSION STATE
# =====================================================

defaults = {
    "records": [],
    "active_image": None,
    "active_name": None,
    "leaf_mask": None,
    "leaf_result": None,
    "analysis_image": None,
    "selected_point": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# 4. IMAGE PROCESSING FUNCTIONS
# =====================================================

def read_image(upload):
    data = np.frombuffer(upload.getvalue(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def resize_image(img, max_width=1600):
    h, w = img.shape[:2]

    if w > max_width:
        ratio = max_width / w
        img = cv2.resize(
            img,
            (max_width, int(h * ratio)),
            interpolation=cv2.INTER_AREA
        )

    return img


def get_green_mask(img):
    """
    Combines HSV green detection and Excess Green.
    Thresholds should be adjusted for lighting and crop.
    """

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    hsv_mask = (
        (h >= 25) &
        (h <= 100) &
        (s >= 35) &
        (v >= 25)
    )

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(float)

    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    exg = 2 * g - r - b

    exg_mask = exg > 15

    mask = (hsv_mask & exg_mask).astype(np.uint8) * 255

    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    return mask, exg


def get_selected_component(mask, point=None):
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(mask, 8)
    )

    valid = [
        i for i in range(1, count)
        if stats[i, cv2.CC_STAT_AREA] >= 100
    ]

    if not valid:
        return np.zeros_like(mask)

    if point is None:
        selected = max(
            valid,
            key=lambda i: stats[i, cv2.CC_STAT_AREA]
        )
    else:
        x, y = point
        h, w = mask.shape

        x = np.clip(int(x), 0, w - 1)
        y = np.clip(int(y), 0, h - 1)

        label = labels[y, x]

        if label in valid:
            selected = label
        else:
            selected = min(
                valid,
                key=lambda i: np.hypot(
                    centroids[i][0] - x,
                    centroids[i][1] - y
                )
            )

    return (labels == selected).astype(np.uint8) * 255


# =====================================================
# 5. LEAF MORPHOMETRY
# =====================================================

def analyze_leaf(img, cm_per_pixel, point=None):

    green_mask, exg = get_green_mask(img)

    leaf_mask = get_selected_component(
        green_mask, point
    )

    contours, _ = cv2.findContours(
        leaf_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None, None, None

    contour = max(contours, key=cv2.contourArea)

    pixel_area = cv2.contourArea(contour)
    pixel_perimeter = cv2.arcLength(contour, True)

    rect = cv2.minAreaRect(contour)

    _, (rw, rh), angle = rect

    length_px = max(rw, rh)
    width_px = min(rw, rh)

    area_cm2 = pixel_area * cm_per_pixel ** 2
    perimeter_cm = pixel_perimeter * cm_per_pixel
    length_cm = length_px * cm_per_pixel
    width_cm = width_px * cm_per_pixel

    aspect_ratio = (
        length_px / width_px if width_px > 0 else 0
    )

    circularity = (
        4 * np.pi * pixel_area / pixel_perimeter ** 2
        if pixel_perimeter > 0 else 0
    )

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)

    solidity = (
        pixel_area / hull_area if hull_area > 0 else 0
    )

    # Color analysis only within segmented leaf
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    selected = leaf_mask > 0

    mean_hsv = np.mean(
        hsv[selected], axis=0
    )

    mean_rgb = np.mean(
        rgb[selected], axis=0
    )

    exg_mean = float(np.mean(exg[selected]))

    # DGCI: normalized color index
    H = hsv[:, :, 0].astype(float) / 180
    S = hsv[:, :, 1].astype(float) / 255
    V = hsv[:, :, 2].astype(float) / 255

    dgci = (
        ((H - 0.167) / 0.167)
        + (1 - S)
        + (1 - V)
    ) / 3

    dgci_mean = float(np.mean(dgci[selected]))

    # Visual yellow/brown pixel estimates
    yellow = (
        (hsv[:, :, 0] >= 15) &
        (hsv[:, :, 0] <= 35) &
        (hsv[:, :, 1] >= 35) &
        selected
    )

    brown = (
        (hsv[:, :, 0] >= 5) &
        (hsv[:, :, 0] <= 25) &
        (hsv[:, :, 1] >= 45) &
        (hsv[:, :, 2] < 160) &
        selected
    )

    yellow_pct = np.sum(yellow) / max(np.sum(selected), 1) * 100
    brown_pct = np.sum(brown) / max(np.sum(selected), 1) * 100

    annotated = img.copy()

    cv2.drawContours(
        annotated, [contour], -1, (0, 255, 170), 3
    )

    # Centroid
    M = cv2.moments(contour)

    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        cv2.circle(
            annotated, (cx, cy), 6, (255, 0, 0), -1
        )

    metrics = {
        "Leaf Area (cm2)": round(area_cm2, 2),
        "Perimeter (cm)": round(perimeter_cm, 2),
        "Length (cm)": round(length_cm, 2),
        "Width (cm)": round(width_cm, 2),
        "Aspect Ratio": round(aspect_ratio, 3),
        "Circularity": round(circularity, 3),
        "Solidity": round(solidity, 3),
        "Mean Red": round(mean_rgb[0], 2),
        "Mean Green": round(mean_rgb[1], 2),
        "Mean Blue": round(mean_rgb[2], 2),
        "Mean Hue": round(float(mean_hsv[0]), 2),
        "Mean Saturation": round(float(mean_hsv[1]), 2),
        "Mean Brightness": round(float(mean_hsv[2]), 2),
        "Excess Green": round(exg_mean, 2),
        "DGCI": round(dgci_mean, 4),
        "Yellow Area (%)": round(yellow_pct, 2),
        "Brown Area (%)": round(brown_pct, 2)
    }

    return annotated, leaf_mask, metrics


# =====================================================
# 6. CANOPY ANALYSIS
# =====================================================

def analyze_canopy(img, k_value):

    mask, exg = get_green_mask(img)

    total_pixels = mask.size
    green_pixels = np.sum(mask > 0)

    canopy_cover = (
        green_pixels / total_pixels * 100
    )

    gap_fraction = 1 - canopy_cover / 100

    if 0 < gap_fraction < 1:
        pai = -np.log(gap_fraction) / k_value
    else:
        pai = 0 if gap_fraction >= 1 else float("inf")

    output = img.copy()

    output[mask > 0] = (
        output[mask > 0] * 0.45 +
        np.array([0, 255, 100]) * 0.55
    ).astype(np.uint8)

    return output, mask, {
        "Canopy Cover (%)": round(canopy_cover, 2),
        "Gap Fraction": round(gap_fraction, 4),
        "Optical PAI Estimate": round(pai, 3),
        "Green Pixels (%)": round(canopy_cover, 2),
        "Extinction Coefficient": k_value
    }


# =====================================================
# 7. VISUALIZATION
# =====================================================

def show_color_chart(metrics):

    values = [
        metrics["Mean Red"],
        metrics["Mean Green"],
        metrics["Mean Blue"]
    ]

    fig, ax = plt.subplots(figsize=(6, 3))

    ax.bar(
        ["Red", "Green", "Blue"],
        values
    )

    ax.set_title("Mean Leaf RGB Profile")
    ax.set_ylabel("Mean Pixel Intensity")
    ax.set_ylim(0, 255)

    st.pyplot(fig)
    plt.close(fig)


def show_comparison(df):

    if len(df) < 2:
        st.info("Add at least two samples for comparison.")
        return

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(
        df.index + 1,
        df["Leaf Area (cm2)"],
        marker="o",
        label="Leaf Area"
    )

    ax.set_xlabel("Sample")
    ax.set_ylabel("Leaf Area (cm²)")
    ax.set_title("Leaf Area Comparison")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)


# =====================================================
# 8. SIDEBAR
# =====================================================

st.sidebar.title("🌿 AgriPheno Pro")

st.sidebar.caption(
    "Digital Plant Phenotyping | Research Edition"
)

st.sidebar.markdown("---")

mode = st.sidebar.radio(
    "WORKSPACE",
    [
        "Dashboard",
        "Leaf Morphometry",
        "Canopy Analysis",
        "Research Data",
        "AI Agronomic Report"
    ]
)

st.sidebar.markdown("---")
st.sidebar.subheader("Research Configuration")

project = st.sidebar.text_input(
    "Project Name",
    "Plant Phenotyping Experiment"
)

crop = st.sidebar.selectbox(
    "Crop",
    [
        "Wheat", "Rice", "Maize",
        "Cotton", "Soybean",
        "Mungbean", "Clusterbean",
        "Other"
    ]
)

treatment = st.sidebar.text_input(
    "Treatment",
    "T1"
)

replication = st.sidebar.text_input(
    "Replication",
    "R1"
)

sample_id = st.sidebar.text_input(
    "Sample ID",
    "S01"
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Developed for digital agronomy research."
)


# =====================================================
# 9. IMAGE UPLOAD
# =====================================================

def image_input():

    source = st.radio(
        "Image Source",
        ["Gallery Upload", "Live Camera"],
        horizontal=True
    )

    if source == "Live Camera":
        upload = st.camera_input("Capture plant image")
    else:
        upload = st.file_uploader(
            "Upload plant image",
            type=["jpg", "jpeg", "png", "webp"]
        )

    if upload is not None:

        image_id = (
            upload.name + str(len(upload.getvalue()))
        )

        if st.session_state.active_name != image_id:

            img = read_image(upload)

            if img is not None:

                img = resize_image(img)

                st.session_state.active_image = img
                st.session_state.active_name = image_id
                st.session_state.leaf_result = None
                st.session_state.analysis_image = None

    return st.session_state.active_image


# =====================================================
# 10. DASHBOARD
# =====================================================

if mode == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>🌿 AgriPheno Pro</h1>
        <h3 style="color:#d1fae5 !important">
        Intelligent Plant Phenotyping Platform
        </h3>
        <p>
        Computer Vision | Leaf Morphometry |
        Canopy Analysis | Digital Agronomy
        </p>
    </div>
    """, unsafe_allow_html=True)

    df = pd.DataFrame(st.session_state.records)

    a, b, c, d = st.columns(4)

    a.metric("Total Samples", len(df))

    if not df.empty:
        b.metric(
            "Average Leaf Area",
            f"{df['Leaf Area (cm2)'].mean():.2f} cm²"
        )
        c.metric(
            "Average Length",
            f"{df['Length (cm)'].mean():.2f} cm"
        )
        d.metric(
            "Average Width",
            f"{df['Width (cm)'].mean():.2f} cm"
        )
    else:
        b.metric("Average Leaf Area", "--")
        c.metric("Average Length", "--")
        d.metric("Average Width", "--")

    st.markdown("### Research Modules")

    c1, c2, c3 = st.columns(3)

    c1.info("🌱 Leaf Morphometry\n\nLeaf measurements and shape analysis.")

    c2.info("🌾 Canopy Analysis\n\nGreen cover and optical PAI.")

    c3.info("📊 Research Analytics\n\nSample records and comparisons.")


# =====================================================
# 11. LEAF MORPHOMETRY
# =====================================================

elif mode == "Leaf Morphometry":

    st.title("🌿 Advanced Leaf Morphometry")

    img = image_input()

    if img is not None:

        st.markdown("### Calibration")

        col1, col2 = st.columns(2)

        reference_cm = col1.number_input(
            "Known reference length (cm)",
            min_value=0.1,
            value=5.0,
            step=0.5
        )

        reference_px = col2.number_input(
            "Reference length in image (pixels)",
            min_value=1.0,
            value=500.0,
            step=10.0,
            help="Enter the pixel distance corresponding to your physical reference."
        )

        cm_per_pixel = reference_cm / reference_px

        st.caption(
            f"Calibration: {cm_per_pixel:.6f} cm/pixel"
        )

        st.markdown("### Select Leaf")

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        point = None

        if HAS_CLICK:

            coords = streamlit_image_coordinates(
                rgb,
                key="leaf_click"
            )

            if coords is not None:
                point = (
                    coords["x"],
                    coords["y"]
                )
                st.caption(
                    f"Selected pixel: {point}"
                )
        else:
            st.warning(
                "Install streamlit-image-coordinates for "
                "direct leaf selection. The largest green "
                "component will be selected automatically."
            )

        if st.button(
            "🔬 Analyze Leaf",
            use_container_width=True
        ):

            annotated, mask, metrics = analyze_leaf(
                img,
                cm_per_pixel,
                point
            )

            if metrics is not None:

                st.session_state.leaf_result = metrics
                st.session_state.analysis_image = annotated
                st.session_state.leaf_mask = mask

                st.rerun()

            else:
                st.error(
                    "No leaf detected. Improve image lighting "
                    "or background contrast and try again."
                )

        if st.session_state.leaf_result is not None:

            metrics = st.session_state.leaf_result

            st.markdown("---")
            st.subheader("Analysis Results")

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    cv2.cvtColor(
                        st.session_state.analysis_image,
                        cv2.COLOR_BGR2RGB
                    ),
                    caption="Detected Leaf Boundary"
                )

            with col2:
                st.image(
                    st.session_state.leaf_mask,
                    caption="Binary Segmentation Mask"
                )

            m1, m2, m3 = st.columns(3)

            m1.metric(
                "Leaf Area",
                f"{metrics['Leaf Area (cm2)']:.2f} cm²"
            )

            m2.metric(
                "Length",
                f"{metrics['Length (cm)']:.2f} cm"
            )

            m3.metric(
                "Width",
                f"{metrics['Width (cm)']:.2f} cm"
            )

            m4, m5, m6 = st.columns(3)

            m4.metric(
                "Perimeter",
                f"{metrics['Perimeter (cm)']:.2f} cm"
            )

            m5.metric(
                "Circularity",
                metrics["Circularity"]
            )

            m6.metric(
                "Solidity",
                metrics["Solidity"]
            )

            st.markdown("### Leaf Color Profile")

            show_color_chart(metrics)

            st.dataframe(
                pd.DataFrame(
                    metrics.items(),
                    columns=["Parameter", "Value"]
                ),
                use_container_width=True,
                hide_index=True
            )

            if st.button("Save Sample to Research Data"):

                record = {
                    "Date": datetime.now().strftime(
                        "%Y-%m-%d %H:%M"
                    ),
                    "Project": project,
                    "Crop": crop,
                    "Treatment": treatment,
                    "Replication": replication,
                    "Sample ID": sample_id,
                    "Calibration (cm/px)": cm_per_pixel,
                    **metrics
                }

                st.session_state.records.append(record)

                st.success("Sample saved successfully!")


# =====================================================
# 12. CANOPY ANALYSIS
# =====================================================

elif mode == "Canopy Analysis":

    st.title("🌾 Canopy Cover & Optical PAI")

    img = image_input()

    if img is not None:

        st.info(
            "Use a representative downward-looking canopy "
            "image with consistent lighting and exposure."
        )

        k_value = st.slider(
            "Canopy Extinction Coefficient (k)",
            0.1, 1.0, 0.5, 0.05
        )

        if st.button(
            "Analyze Canopy",
            use_container_width=True
        ):

            overlay, mask, metrics = analyze_canopy(
                img, k_value
            )

            st.image(
                cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
                caption="Canopy Segmentation Overlay"
            )

            a, b, c = st.columns(3)

            a.metric(
                "Canopy Cover",
                f"{metrics['Canopy Cover (%)']}%"
            )

            b.metric(
                "Gap Fraction",
                metrics["Gap Fraction"]
            )

            c.metric(
                "Optical PAI",
                metrics["Optical PAI Estimate"]
            )

            st.image(
                mask,
                caption="Binary Canopy Mask"
            )

            st.warning(
                "Optical PAI is a model-based estimate, not "
                "a direct LAI measurement. Clumping, view "
                "angle, illumination and soil background "
                "affect the result. Validate against field "
                "measurements before reporting LAI."
            )

            st.json(metrics)


# =====================================================
# 13. RESEARCH DATA
# =====================================================

elif mode == "Research Data":

    st.title("📊 Research Data Management")

    if st.session_state.records:

        df = pd.DataFrame(
            st.session_state.records
        )

        st.dataframe(
            df,
            use_container_width=True
        )

        st.markdown("### Sample Comparison")

        show_comparison(df)

        csv = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download CSV",
            csv,
            "agripheno_research_data.csv",
            "text/csv",
            use_container_width=True
        )

        excel_buffer = io.BytesIO()

        with pd.ExcelWriter(
            excel_buffer,
            engine="openpyxl"
        ) as writer:

            df.to_excel(
                writer,
                index=False,
                sheet_name="Phenotyping Data"
            )

        st.download_button(
            "⬇️ Download Excel",
            excel_buffer.getvalue(),
            "agripheno_research_data.xlsx",
            use_container_width=True
        )

        if st.button("Clear Session Records"):
            st.session_state.records = []
            st.rerun()

    else:
        st.info(
            "No records available. First analyze and save "
            "leaf samples."
        )


# =====================================================
# 14. AI AGRONOMIC REPORT
# =====================================================

elif mode == "AI Agronomic Report":

    st.title("🤖 AI Agronomic Research Assistant")

    if not st.session_state.records:

        st.info(
            "Save some measurements before generating "
            "an agronomic report."
        )

    else:

        df = pd.DataFrame(
            st.session_state.records
        )

        st.dataframe(
            df,
            use_container_width=True
        )

        if st.button(
            "Generate AI Research Report",
            use_container_width=True
        ):

            if client is None:

                st.error(
                    "GROQ_API_KEY is missing. Configure "
                    "your API key in environment variables "
                    "or Streamlit secrets."
                )

            else:

                summary = df.describe(
                    include="all"
                ).to_string()

                prompt = f"""
You are an agricultural research assistant.

Analyze the following plant phenotyping dataset.

Crop: {crop}
Project: {project}

Dataset summary:
{summary}

Provide:

1. Key observations.
2. Leaf growth and morphology interpretation.
3. Leaf color and visual condition interpretation.
4. Differences between samples, treatments and replications.
5. Possible agronomic explanations.
6. Limitations of image-based measurements.
7. Recommendations for further experiments.

Important:
Do not invent experimental findings.
Do not claim that DGCI is a measured SPAD value.
Distinguish observations from hypotheses.
Do not claim statistical significance without
an appropriate statistical test.
"""

                with st.spinner(
                    "Analyzing research data..."
                ):

                    try:

                        response = client.chat.completions.create(
                            model="openai/gpt-oss-20b",
                            messages=[
                                {
                                    "role": "system",
                                    "content": (
                                        "You are a scientific "
                                        "agronomy research assistant."
                                    )
                                },
                                {
                                    "role": "user",
                                    "content": prompt
                                }
                            ],
                            temperature=0.2
                        )

                        st.markdown("### Research Report")

                        st.markdown(
                            response.choices[0].message.content
                        )

                    except Exception as error:

                        st.error(
                            f"AI API Error: {error}"
                        )


# =====================================================
# 15. FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;color:#94a3b8;">
    🌿 AgriPheno Pro | Digital Plant Phenotyping
    <br>
    Computer Vision • Agronomy • Research Analytics
    </div>
    """,
    unsafe_allow_html=True
)
