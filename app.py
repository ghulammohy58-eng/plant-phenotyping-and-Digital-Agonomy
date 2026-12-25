import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from openai import OpenAI

# Page Config
st.set_page_config(
    page_title="AgriPheno Pro | Plant Phenotyping & Digital Agronomy",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS Styling for Professional Dark Theme
st.markdown(
    """
    <style>
    .main { background-color: #070B14; color: #F3F4F6; }
    .stSidebar { background-color: #0B132B; }
    h1, h2, h3 { color: #10B981; font-family: 'Inter', sans-serif; }
    .metric-card { background-color: #111827; padding: 20px; border-radius: 12px; border: 1px solid #1F2937; box-shadow: 0 4px 6px rgba(0,0,0,0.3); }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize Groq Client
groq_api_key = os.environ.get("GROQ_API_KEY", "")
client = None
if groq_api_key:
    client = OpenAI(api_key=groq_api_key, base_url="https://api.groq.com/openai/v1")

st.sidebar.title("🌱 AgriPheno Pro")
st.sidebar.markdown("---")
app_mode = st.sidebar.selectbox(
    "Navigation Module",
    [
        "1. Leaf Analysis & Morphometry",
        "2. Canopy Cover & PAI / LAI",
        "3. Field Data Logger & AI Report",
    ],
)

# Calibration & alignment controls
st.sidebar.markdown("### Calibration")
marker_spacing_cm = st.sidebar.number_input(
    "Marker Ring Diameter / Span (cm)",
    min_value=1.0,
    max_value=100.0,
    value=20.0,
    step=0.5,
)
calibration_multiplier = st.sidebar.number_input(
    "Scale Correction Factor (cm/px multiplier)",
    min_value=0.1,
    max_value=5.0,
    value=1.0,
    step=0.01,
    help="Use e.g. sqrt(16.08 / 26.88) only after verifying physical marker spacing.",
)
perimeter_mode = st.sidebar.selectbox(
    "Perimeter Calculation",
    ["Outer Contours Only (Petiole-style)", "Outer + Inner Holes"],
)
ignore_overlay_halo = st.sidebar.checkbox(
    "Exclude Petiole-style Lime Halo / Badge", value=True
)


def generate_synthetic_leaf():
    img = np.ones((600, 600, 3), dtype=np.uint8) * 240
    cv2.circle(img, (300, 300), 220, (255, 255, 255), -1)
    cv2.circle(img, (300, 300), 220, (100, 100, 100), 4)
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    for a in angles:
        cx = int(300 + 180 * np.cos(a))
        cy = int(300 + 180 * np.sin(a))
        cv2.rectangle(img, (cx - 12, cy - 12), (cx + 12, cy + 12), (0, 0, 0), -1)
        cv2.rectangle(img, (cx - 6, cy - 6), (cx + 6, cy + 6), (255, 255, 255), -1)
    pts = np.array(
        [
            [300, 150],
            [350, 220],
            [360, 320],
            [330, 420],
            [300, 460],
            [270, 420],
            [240, 320],
            [250, 220],
        ],
        np.int32,
    )
    cv2.fillPoly(img, [pts], (45, 140, 55))
    cv2.circle(img, (290, 360), 30, (30, 200, 230), -1)
    return img


def estimate_scale_from_markers(bgr_img, fallback_span_cm=20.0):
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    cx, cy = w / 2.0, h / 2.0
    centers = []

    if hasattr(cv2, "aruco"):
        try:
            aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            params = cv2.aruco.DetectorParameters()
            detector = cv2.aruco.ArucoDetector(aruco_dict, params)
            corners, _, _ = detector.detectMarkers(gray)
            if corners:
                for corner in corners:
                    pts = corner[0]
                    centers.append((float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))))
        except Exception:
            centers = []

    if len(centers) < 3:
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10
        )
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        min_area = (min(h, w) * 0.01) ** 2
        max_area = (min(h, w) * 0.10) ** 2
        centers = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if min_area <= area <= max_area:
                x, y, bw, bh = cv2.boundingRect(cnt)
                aspect = bw / float(bh) if bh else 0
                if 0.65 <= aspect <= 1.4:
                    mx, my = x + bw / 2.0, y + bh / 2.0
                    if np.hypot(mx - cx, my - cy) > min(h, w) * 0.14:
                        centers.append((mx, my))

    if len(centers) >= 3:
        pts = np.array(centers, dtype=np.float32)
        dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        span_px = (
            float(np.percentile(dists[dists > 0], 90)) if np.any(dists > 0) else 440.0
        )
        if span_px > 50:
            return fallback_span_cm / span_px, len(centers)

    return fallback_span_cm / 440.0, 0


def segment_true_leaf(bgr_img, remove_halo=True):
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    leaf_mask = (
        (h_ch >= 28)
        & (h_ch <= 92)
        & (s_ch >= 45)
        & (v_ch >= 35)
        & (v_ch <= 220)
    ).astype(np.uint8) * 255

    if remove_halo:
        halo_mask = (
            (h_ch >= 22) & (h_ch <= 48) & (s_ch >= 110) & (v_ch >= 185)
        ).astype(np.uint8) * 255
        halo_dilated = cv2.dilate(halo_mask, np.ones((9, 9), np.uint8), iterations=1)
        leaf_mask = cv2.bitwise_and(leaf_mask, cv2.bitwise_not(halo_dilated))

        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        badge_mask = (gray > 205).astype(np.uint8) * 255
        leaf_mask = cv2.bitwise_and(leaf_mask, cv2.bitwise_not(badge_mask))

    kernel = np.ones((3, 3), np.uint8)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return leaf_mask


if "sample_img" not in st.session_state:
    st.session_state["sample_img"] = generate_synthetic_leaf()

# --- MODULE 1: LEAF ANALYSIS ---
if app_mode == "1. Leaf Analysis & Morphometry":
    st.title("🌿 Leaf Analysis & Morphometry Suite")
    st.markdown(
        "Measure leaf area, perimeter, length, width, and chlorophyll/nitrogen greenness index (DGCI) with precision calibration."
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Image Source")
        source_option = st.radio(
            "Select Input Source", ["Synthetic Field Sample", "Upload Leaf Photo"]
        )
        if source_option == "Upload Leaf Photo":
            uploaded_file = st.file_uploader(
                "Upload leaf image (.jpg, .png)", type=["jpg", "jpeg", "png"]
            )
            if uploaded_file is not None:
                file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                decoded = cv2.imdecode(file_bytes, 1)
                if decoded is not None:
                    st.session_state["sample_img"] = decoded

        img = st.session_state["sample_img"]
        st.image(
            cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
            caption="Active Specimen Feed",
            use_container_width=True,
        )

    with col2:
        st.subheader("Telemetry & Measurements")

        base_cm_per_pixel, detected_markers = estimate_scale_from_markers(
            img, fallback_span_cm=marker_spacing_cm
        )
        cm_per_pixel = base_cm_per_pixel * calibration_multiplier
        leaf_mask = segment_true_leaf(img, remove_halo=ignore_overlay_halo)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            leaf_mask, connectivity=8
        )
        valid_labels = [
            i for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] >= 150
        ]

        if valid_labels:
            combined_mask = np.isin(labels, valid_labels).astype(np.uint8) * 255
            pixel_area = float(np.sum(combined_mask > 0))

            if perimeter_mode == "Outer Contours Only (Petiole-style)":
                contours, hierarchy = cv2.findContours(
                    combined_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
                )
                if hierarchy is not None:
                    outer_indices = [
                        i for i, h_row in enumerate(hierarchy[0]) if h_row[3] == -1
                    ]
                    pixel_perim = float(
                        sum(cv2.arcLength(contours[i], True) for i in outer_indices)
                    )
                else:
                    pixel_perim = 0.0
            else:
                contours, _ = cv2.findContours(
                    combined_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
                )
                pixel_perim = float(sum(cv2.arcLength(cnt, True) for cnt in contours))

            area_cm2 = pixel_area * (cm_per_pixel**2)
            perim_cm = pixel_perim * cm_per_pixel

            ys, xs = np.where(combined_mask > 0)
            rect = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
            (_, _), (rw, rh), _ = rect
            length_cm = max(rw, rh) * cm_per_pixel
            width_cm = min(rw, rh) * cm_per_pixel
            leaf_pixels_bool = combined_mask > 0
        else:
            area_cm2, perim_cm, length_cm, width_cm = 0.0, 0.0, 0.0, 0.0
            leaf_pixels_bool = np.zeros(img.shape[:2], dtype=bool)

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        H = hsv[:, :, 0].astype(float) / 180.0
        S = hsv[:, :, 1].astype(float) / 255.0
        V = hsv[:, :, 2].astype(float) / 255.0
        dgci = ((H - 0.167) / 0.167 + (1.0 - S) + (1.0 - V)) / 3.0

        if np.any(leaf_pixels_bool):
            mean_dgci = float(np.mean(dgci[leaf_pixels_bool]))
        else:
            mean_dgci = float(np.mean(dgci[V > 0.1])) if np.any(V > 0.1) else 0.0
        dgci_100 = mean_dgci * 100.0
        est_spad = max(15.0, min(65.0, dgci_100 * 0.9 + 10))

        st.caption(
            f"Calibration Markers Detected: {detected_markers} | Scale: {cm_per_pixel:.4f} cm/px"
        )
        st.metric("Leaf Area", f"{area_cm2:.2f} cm²")
        st.metric("Leaf Perimeter", f"{perim_cm:.2f} cm")
        st.metric("Leaf Length x Width", f"{length_cm:.2f} cm × {width_cm:.2f} cm")
        st.metric(
            "Dark Green Color Index (DGCI)", f"{mean_dgci:.4f} ({dgci_100:.1f}%)"
        )
        st.metric("Estimated SPAD Chlorophyll", f"{est_spad:.1f}")

# --- MODULE 2: CANOPY & PAI/LAI ---
elif app_mode == "2. Canopy Cover & PAI / LAI":
    st.title("🌾 Canopy Cover & LAI Inversion")
    st.markdown(
        "Analyze top-down field crop imagery for canopy cover percentage, gap fraction, and Plant Area Index (PAI)."
    )

    crop_type = st.selectbox(
        "Select Field Crop Type",
        ["Maize", "Wheat", "Rice", "Soybean / Cotton", "Sugarcane"],
    )
    k_preset = {
        "Maize": 0.5,
        "Wheat": 0.45,
        "Rice": 0.5,
        "Soybean / Cotton": 0.6,
        "Sugarcane": 0.55,
    }[crop_type]
    ext_coeff = st.slider("Extinction Coefficient (k)", 0.1, 1.0, k_preset, 0.05)

    img = st.session_state["sample_img"]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    canopy_cover = (np.sum(thresh == 255) / gray.size) * 100.0
    gap_frac = max(0.01, min(0.99, 1.0 - (canopy_cover / 100.0)))
    lai = -np.log(gap_frac) / ext_coeff

    col1, col2, col3 = st.columns(3)
    col1.metric("Canopy Cover", f"{canopy_cover:.2f} %")
    col2.metric("Gap Fraction (Porosity)", f"{gap_frac:.3f}")
    col3.metric("Estimated LAI / PAI", f"{lai:.2f}")

# --- MODULE 3: FIELD DATA LOGGER & AI REPORT ---
elif app_mode == "3. Field Data Logger & AI Report":
    st.title("📊 Field Data Logger & Groq AI Diagnostics")
    st.markdown(
        "Export session records and generate professional agronomic fertilizer recommendations using Groq (`openai/gpt-oss-20b`)."
    )

    if st.button("Generate AI Agronomic Report"):
        if not client:
            st.warning(
                "⚠️ GROQ_API_KEY environment variable not detected. Showing simulated expert report:"
            )
            st.info(
                """
            **AGRONOMIC AI EXPERT REPORT (Simulated)**
            1. **Vigor Assessment**: Plant canopy demonstrates healthy overall green foliage with normal area development.
            2. **Nitrogen Status**: DGCI and estimated SPAD indicate moderate to optimum nitrogen levels.
            3. **Recommendations**: Maintain current irrigation schedule. Consider variable-rate top-dress nitrogen fertilizer if lower leaves show early chlorosis.
            """
            )
        else:
            with st.spinner("Analyzing with Groq (openai/gpt-oss-20b)..."):
                prompt = "You are an expert senior agronomist. Provide a professional crop health and fertilization report based on standard field phenotyping data."
                try:
                    response = client.responses.create(
                        input=prompt, model="openai/gpt-oss-20b"
                    )
                    st.success("Report Generated Successfully!")
                    st.write(response.output_text)
                except Exception as e:
                    st.error(f"API Error: {e}")
