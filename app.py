import streamlit as st
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import io
import math
from datetime import datetime
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor
from openai import OpenAI

# Optional image click component
try:
    from streamlit_image_coordinates import streamlit_image_coordinates
    CLICK_COMPONENT = True
except ImportError:
    CLICK_COMPONENT = False


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AgriPheno Pro | Plant Phenotyping",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #08130F;
    color: #E7F2EA;
}

[data-testid="stSidebar"] {
    background-color: #10251B;
}

h1, h2, h3 {
    color: #9BE7B0 !important;
}

.metric-card {
    background: #14291F;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #28563B;
    margin-bottom: 10px;
}

.metric-value {
    font-size: 27px;
    font-weight: bold;
    color: #9BE7B0;
}

.metric-label {
    font-size: 13px;
    color: #B6CDBD;
}

div.stButton > button {
    background-color: #1E7B45;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #279B59;
    color: white;
}

div[data-testid="stFileUploader"] {
    background: #14291F;
    border-radius: 10px;
    padding: 12px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# CONSTANTS
# =========================================================

BOARD_WIDTH_MM = 200
BOARD_HEIGHT_MM = 150
PIXELS_PER_MM = 10

BOARD_WIDTH_PX = BOARD_WIDTH_MM * PIXELS_PER_MM
BOARD_HEIGHT_PX = BOARD_HEIGHT_MM * PIXELS_PER_MM

MARKER_SIZE_MM = 20
MARKER_MARGIN_MM = 5

ARUCO_DICT_ID = cv2.aruco.DICT_4X4_50

ARUCO_MARKER_IDS = [0, 1, 2, 3]


# =========================================================
# SESSION STATE
# =========================================================

if "measurements" not in st.session_state:
    st.session_state.measurements = []

if "calibration_data" not in st.session_state:
    st.session_state.calibration_data = None

if "leaf_results" not in st.session_state:
    st.session_state.leaf_results = None


# =========================================================
# IMAGE UTILITIES
# =========================================================

def resize_image(image, max_side=2400):

    h, w = image.shape[:2]

    scale = min(1.0, max_side / max(h, w))

    if scale < 1.0:
        image = cv2.resize(
            image,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA
        )

    return image


def convert_uploaded_image(uploaded_file):

    image = Image.open(uploaded_file).convert("RGB")

    image = np.array(image)

    image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    return image


def show_image(image, caption=None):

    if image is None:
        return

    if len(image.shape) == 2:
        st.image(
            image,
            caption=caption,
            use_container_width=True
        )
    else:
        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        st.image(
            rgb,
            caption=caption,
            use_container_width=True
        )


# =========================================================
# METRIC CARD
# =========================================================

def metric_card(label, value, unit=""):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">
                {value} {unit}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# IMAGE SEGMENTATION
# =========================================================

def segment_green_leaf(image):

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    lower_green = np.array([25, 35, 25])
    upper_green = np.array([100, 255, 255])

    mask = cv2.inRange(
        hsv,
        lower_green,
        upper_green
    )

    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    return mask


# =========================================================
# SELECT LARGEST CONNECTED COMPONENT
# =========================================================

def largest_component(mask):

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    if count <= 1:
        return np.zeros_like(mask)

    largest_index = 1 + np.argmax(
        stats[1:, cv2.CC_STAT_AREA]
    )

    result = np.zeros_like(mask)

    result[labels == largest_index] = 255

    return result


# =========================================================
# IMAGE CONTOUR
# =========================================================

def get_leaf_contour(mask):

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    return max(
        contours,
        key=cv2.contourArea
    )
# =========================================================
# ARUCO MARKER GENERATION
# =========================================================

def get_aruco_dictionary():

    return cv2.aruco.getPredefinedDictionary(
        ARUCO_DICT_ID
    )


def generate_aruco_marker(marker_id, size_px=200):

    dictionary = get_aruco_dictionary()

    if hasattr(cv2.aruco, "generateImageMarker"):

        marker = cv2.aruco.generateImageMarker(
            dictionary,
            marker_id,
            size_px
        )

    else:

        marker = cv2.aruco.drawMarker(
            dictionary,
            marker_id,
            size_px
        )

    return marker


# =========================================================
# CALIBRATION PAD PAGE
# =========================================================

elif page == "Calibration Pad":

    st.title("📏 AgriPheno Pro Calibration Pad")

    st.write(
        "Generate and download the standardized "
        "200 × 150 mm calibration board."
    )

    st.info(
        """
        Calibration Board Specifications:

        • Board Size: 200 × 150 mm
        • ArUco Dictionary: DICT_4X4_50
        • Marker IDs: 0, 1, 2, 3
        • Marker Size: 20 × 20 mm
        • Resolution: 10 pixels/mm
        """
    )

    # Generate calibration board

    board = generate_calibration_board()

    st.subheader("Calibration Board Preview")

    st.image(
        board,
        caption="AgriPheno Pro Standard Calibration Board",
        use_container_width=True
    )

    st.divider()

    # Generate PDF

    try:

        pdf_data = create_calibration_pdf()

        st.download_button(
            label="⬇️ Download Calibration Pad PDF",
            data=pdf_data,
            file_name="AgriPheno_Calibration_Pad.pdf",
            mime="application/pdf",
            key="download_calibration_pad",
            use_container_width=True
        )

        st.success(
            "Calibration Pad PDF is ready."
        )

    except Exception as e:

        st.error(
            f"PDF generation failed: {str(e)}"
        )

    st.divider()

    # Download PNG alternative

    try:

        png_buffer = io.BytesIO()

        Image.fromarray(board).save(
            png_buffer,
            format="PNG"
        )

        png_data = png_buffer.getvalue()

        st.download_button(
            label="⬇️ Download Calibration Pad PNG",
            data=png_data,
            file_name="AgriPheno_Calibration_Pad.png",
            mime="image/png",
            key="download_calibration_png",
            use_container_width=True
        )

    except Exception as e:

        st.error(
            f"PNG generation failed: {str(e)}"
        )

    st.divider()

    # Printing instructions

    st.subheader("Printing Instructions")

    st.markdown(
        """
        1. Download the PDF file.
        2. Open it in a PDF viewer.
        3. Select **Actual Size / 100%**.
        4. Disable **Fit to Page**.
        5. Print on matte white paper.
        6. Verify the printed board using a ruler.

        **Physical dimensions must be exactly 200 × 150 mm.**
        """
    )

    st.warning(
        """
        Important: Do not use a resized or stretched image.
        Incorrect printing scale will produce inaccurate
        leaf area and length measurements.
        """
    )
#  =========================================================
# IMAGE READER IMPORT
# =========================================================

from reportlab.lib.utils import ImageReader


# =========================================================
# ARUCO DETECTOR
# =========================================================

def detect_aruco_markers(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    dictionary = get_aruco_dictionary()

    parameters = cv2.aruco.DetectorParameters()

    if hasattr(cv2.aruco, "ArucoDetector"):

        detector = cv2.aruco.ArucoDetector(
            dictionary,
            parameters
        )

        corners, ids, rejected = (
            detector.detectMarkers(gray)
        )

    else:

        corners, ids, rejected = (
            cv2.aruco.detectMarkers(
                gray,
                dictionary,
                parameters=parameters
            )
        )

    return corners, ids


# =========================================================
# CALIBRATION TARGET POINTS
# =========================================================

def get_expected_marker_corners(marker_id):

    marker_size = (
        MARKER_SIZE_MM * PIXELS_PER_MM
    )

    margin = (
        MARKER_MARGIN_MM * PIXELS_PER_MM
    )

    positions = {

        0: (margin, margin),

        1: (
            BOARD_WIDTH_PX - margin - marker_size,
            margin
        ),

        2: (
            margin,
            BOARD_HEIGHT_PX - margin - marker_size
        ),

        3: (
            BOARD_WIDTH_PX - margin - marker_size,
            BOARD_HEIGHT_PX - margin - marker_size
        )

    }

    x, y = positions[marker_id]

    return np.array(
        [
            [x, y],
            [x + marker_size, y],
            [x + marker_size, y + marker_size],
            [x, y + marker_size]
        ],
        dtype=np.float32
    )


# =========================================================
# PERSPECTIVE CALIBRATION
# =========================================================

def calibrate_image(image):

    corners, ids = detect_aruco_markers(image)

    if ids is None:

        return None, None, (
            "Calibration markers نہیں ملے۔"
        )

    ids = ids.flatten()

    source_points = []
    destination_points = []

    for i, marker_id in enumerate(ids):

        if marker_id not in ARUCO_MARKER_IDS:
            continue

        detected = corners[i].reshape(
            4, 2
        )

        expected = get_expected_marker_corners(
            int(marker_id)
        )

        source_points.extend(detected)
        destination_points.extend(expected)

    if len(source_points) < 16:

        return None, None, (
            "چاروں calibration markers ضروری ہیں۔"
        )

    source_points = np.array(
        source_points,
        dtype=np.float32
    )

    destination_points = np.array(
        destination_points,
        dtype=np.float32
    )

    homography, inliers = cv2.findHomography(
        source_points,
        destination_points,
        method=0
    )

    if homography is None:

        return None, None, (
            "Calibration transform تیار نہیں ہو سکا۔"
        )

    corrected = cv2.warpPerspective(
        image,
        homography,
        (
            BOARD_WIDTH_PX,
            BOARD_HEIGHT_PX
        )
    )

    return corrected, homography, None


# =========================================================
# CALIBRATION VISUALIZATION
# =========================================================

def draw_detected_markers(image):

    output = image.copy()

    corners, ids = detect_aruco_markers(
        output
    )

    if ids is not None:

        cv2.aruco.drawDetectedMarkers(
            output,
            corners,
            ids
        )

    return output
# =========================================================
# LEAF MORPHOMETRY
# =========================================================

def analyze_leaf(image):

    mask = segment_green_leaf(image)

    mask = largest_component(mask)

    contour = get_leaf_contour(mask)

    if contour is None:

        return None, None, None

    area_px = cv2.contourArea(contour)

    perimeter_px = cv2.arcLength(
        contour,
        True
    )

    rect = cv2.minAreaRect(contour)

    width_px, height_px = rect[1]

    length_px = max(
        width_px,
        height_px
    )

    width_px = min(
        width_px,
        height_px
    )

    # Calibration scale:
    # 10 pixels = 1 mm

    area_mm2 = (
        area_px / (PIXELS_PER_MM ** 2)
    )

    perimeter_mm = (
        perimeter_px / PIXELS_PER_MM
    )

    length_mm = (
        length_px / PIXELS_PER_MM
    )

    width_mm = (
        width_px / PIXELS_PER_MM
    )

    aspect_ratio = (
        length_mm / width_mm
        if width_mm > 0 else 0
    )

    circularity = (
        4 * math.pi * area_px /
        (perimeter_px ** 2)
        if perimeter_px > 0 else 0
    )

    hull = cv2.convexHull(contour)

    hull_area = cv2.contourArea(hull)

    solidity = (
        area_px / hull_area
        if hull_area > 0 else 0
    )

    # DGCI calculation

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    selected_pixels = hsv[mask > 0]

    if len(selected_pixels) > 0:

        mean_h = np.mean(
            selected_pixels[:, 0]
        )

        mean_s = np.mean(
            selected_pixels[:, 1]
        )

        mean_v = np.mean(
            selected_pixels[:, 2]
        )

        h_norm = mean_h / 179
        s_norm = mean_s / 255
        v_norm = mean_v / 255

        dgci = (
            (
                (h_norm - 60) / 60
                +
                (1 - s_norm)
                +
                (1 - v_norm)
            ) / 3
        )

    else:

        mean_h = 0
        mean_s = 0
        mean_v = 0
        dgci = 0

    # Yellow and brown pixels

    yellow_mask = cv2.inRange(
        hsv,
        np.array([15, 40, 40]),
        np.array([35, 255, 255])
    )

    brown_mask = cv2.inRange(
        hsv,
        np.array([5, 40, 20]),
        np.array([25, 255, 180])
    )

    total_leaf_pixels = max(
        np.count_nonzero(mask),
        1
    )

    yellow_percent = (
        np.count_nonzero(
            cv2.bitwise_and(
                yellow_mask,
                mask
            )
        ) / total_leaf_pixels
    ) * 100

    brown_percent = (
        np.count_nonzero(
            cv2.bitwise_and(
                brown_mask,
                mask
            )
        ) / total_leaf_pixels
    ) * 100

    results = {

        "Leaf Area": round(
            area_mm2,
            2
        ),

        "Leaf Perimeter": round(
            perimeter_mm,
            2
        ),

        "Leaf Length": round(
            length_mm,
            2
        ),

        "Leaf Width": round(
            width_mm,
            2
        ),

        "Aspect Ratio": round(
            aspect_ratio,
            3
        ),

        "Circularity": round(
            circularity,
            3
        ),

        "Solidity": round(
            solidity,
            3
        ),

        "Mean Hue": round(
            float(mean_h),
            2
        ),

        "Mean Saturation": round(
            float(mean_s),
            2
        ),

        "Mean Brightness": round(
            float(mean_v),
            2
        ),

        "DGCI": round(
            float(dgci),
            3
        ),

        "Yellow Area (%)": round(
            yellow_percent,
            2
        ),

        "Brown Area (%)": round(
            brown_percent,
            2
        )

    }

    output = image.copy()

    cv2.drawContours(
        output,
        [contour],
        -1,
        (0, 255, 0),
        3
    )

    return results, mask, output


# =========================================================
# CANOPY COVER ANALYSIS
# =========================================================

def analyze_canopy(image):

    image = resize_image(image)

    mask = segment_green_leaf(image)

    total_pixels = mask.size

    green_pixels = np.count_nonzero(
        mask
    )

    canopy_cover = (
        green_pixels / total_pixels
    ) * 100

    gap_fraction = (
        1 - green_pixels / total_pixels
    )

    # Simplified optical PAI estimate.
    # This is not a direct LAI measurement.

    if gap_fraction <= 0:

        optical_pai = None

    else:

        optical_pai = (
            -np.log(
                max(gap_fraction, 0.001)
            )
        )

    results = {

        "Canopy Cover (%)": round(
            canopy_cover,
            2
        ),

        "Gap Fraction": round(
            gap_fraction,
            4
        ),

        "Optical PAI Estimate": (
            round(optical_pai, 3)
            if optical_pai is not None
            else None
        )

    }

    return results, mask
# =========================================================
# HEADER
# =========================================================

st.markdown(
    """
    <h1 style="text-align:center;">
        🌱 AgriPheno Pro
    </h1>
    <p style="text-align:center;">
        Plant Phenotyping & Digital Agronomy
    </p>
    """,
    unsafe_allow_html=True
)


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("🌿 AgriPheno Pro")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Calibration Pad",
        "Leaf Morphometry",
        "Canopy Analysis",
        "Research Data",
        "AI Report"
    ]
)


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    st.title("Research Dashboard")

    st.write(
        """
        AgriPheno Pro is a digital plant phenotyping
        application designed for image-based analysis
        of leaf morphology and canopy characteristics.
        """
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        metric_card(
            "Total Measurements",
            len(st.session_state.measurements)
        )

    with col2:

        metric_card(
            "Calibration",
            "Available"
        )

    with col3:

        metric_card(
            "Analysis Modules",
            "3"
        )

    st.subheader("Available Modules")

    st.markdown("""
    - Calibration Pad Generation
    - ArUco Marker Detection
    - Perspective Correction
    - Leaf Area Measurement
    - Leaf Length and Width
    - Aspect Ratio
    - Circularity and Solidity
    - DGCI
    - Yellow and Brown Tissue Estimation
    - Canopy Cover
    - Optical PAI Estimation
    - CSV and Excel Export
    """)


# =========================================================
# CALIBRATION PAD PAGE
# =========================================================

elif page == "Calibration Pad":

    st.title("📏 Calibration Pad")

    st.write(
        "Generate the standardized calibration board "
        "used by this application."
    )

    st.info(
        "Board dimensions: 200 × 150 mm | "
        "ArUco: DICT_4X4_50 | "
        "Marker IDs: 0, 1, 2, 3"
    )

    board = generate_calibration_board()

    st.image(
        board,
        caption="AgriPheno Pro Calibration Board",
        use_container_width=True
    )

    pdf_data = create_calibration_pdf()

    st.download_button(
        label="Download Calibration Pad PDF",
        data=pdf_data,
        file_name="AgriPheno_Calibration_Pad.pdf",
        mime="application/pdf"
    )

    st.warning(
        """
        Print at Actual Size / 100%.
        Disable Fit to Page.
        Verify the board dimensions with a ruler.
        Use a flat, matte print surface.
        """
    )

    st.subheader("Calibration Instructions")

    st.markdown("""
    1. Download the PDF.
    2. Print at 100% scale.
    3. Measure the board; it must be 200 × 150 mm.
    4. Place the leaf flat inside the marker boundaries.
    5. Capture the complete board in the photograph.
    6. Upload that photograph in Leaf Morphometry.
    """)


# =========================================================
# LEAF MORPHOMETRY PAGE
# =========================================================

elif page == "Leaf Morphometry":

    st.title("🍃 Leaf Morphometry")

    uploaded = st.file_uploader(
        "Upload leaf image with calibration board",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:

        image = convert_uploaded_image(
            uploaded
        )

        image = resize_image(image)

        st.subheader("Original Image")

        show_image(image)

        st.subheader("Calibration")

        corrected, homography, error = (
            calibrate_image(image)
        )

        if error:

            st.error(error)

            st.warning(
                "چاروں ArUco markers واضح نظر آنے چاہییں۔"
            )

        else:

            st.success(
                "Perspective correction completed."
            )

            st.image(
                cv2.cvtColor(
                    corrected,
                    cv2.COLOR_BGR2RGB
                ),
                caption="Perspective Corrected Image",
                use_container_width=True
            )

            st.session_state.calibration_data = (
                homography
            )

            st.subheader("Leaf Analysis")

            if st.button(
                "Analyze Leaf",
                type="primary"
            ):

                results, mask, output = (
                    analyze_leaf(corrected)
                )

                if results is None:

                    st.error(
                        "Leaf segmentation failed. "
                        "Try a clearer image with a contrasting background."
                    )

                else:

                    st.session_state.leaf_results = (
                        results
                    )

                    st.session_state.measurements.append(
                        {
                            "Date": datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                            **results
                        }
                    )

                    st.success(
                        "Leaf analysis completed."
                    )

                    st.subheader(
                        "Detected Leaf Boundary"
                    )

                    show_image(output)

                    st.subheader(
                        "Segmentation Mask"
                    )

                    st.image(
                        mask,
                        use_container_width=True
                    )

                    st.subheader(
                        "Morphological Measurements"
                    )

                    columns = st.columns(3)

                    for i, (key, value) in enumerate(
                        results.items()
                    ):

                        with columns[i % 3]:

                            metric_card(
                                key,
                                value
                            )

                    st.info(
                        """
                        DGCI is an image-derived greenness index.
                        It is not a calibrated SPAD chlorophyll reading.
                        """
                    )
# =========================================================
# CANOPY ANALYSIS PAGE
# =========================================================

elif page == "Canopy Analysis":

    st.title("🌾 Canopy Analysis")

    uploaded = st.file_uploader(
        "Upload crop canopy image",
        type=["jpg", "jpeg", "png"],
        key="canopy_upload"
    )

    if uploaded is not None:

        canopy_img = convert_uploaded_image(
            uploaded
        )

        canopy_img = resize_image(
            canopy_img
        )

        st.subheader("Uploaded Canopy Image")

        show_image(canopy_img)

        if st.button(
            "Analyze Canopy",
            type="primary"
        ):

            results, mask = analyze_canopy(
                canopy_img
            )

            st.session_state.canopy_results = (
                results
            )

            st.success(
                "Canopy analysis completed."
            )

            col1, col2, col3 = st.columns(3)

            with col1:

                metric_card(
                    "Canopy Cover",
                    results["Canopy Cover (%)"],
                    "%"
                )

            with col2:

                metric_card(
                    "Gap Fraction",
                    results["Gap Fraction"]
                )

            with col3:

                metric_card(
                    "Optical PAI Estimate",
                    results["Optical PAI Estimate"]
                )

            st.subheader("Green Pixel Segmentation")

            st.image(
                mask,
                caption="Detected Green Canopy",
                use_container_width=True
            )

            st.warning(
                """
                Optical PAI is a simplified image-based estimate.
                It is not equivalent to direct LAI measurement.
                Canopy geometry, leaf angle distribution,
                illumination and camera position affect the result.
                """
            )


# =========================================================
# RESEARCH DATA PAGE
# =========================================================

elif page == "Research Data":

    st.title("📊 Research Data")

    if len(st.session_state.measurements) == 0:

        st.info(
            "No leaf measurements available yet."
        )

    else:

        df = pd.DataFrame(
            st.session_state.measurements
        )

        st.dataframe(
            df,
            use_container_width=True
        )

        st.subheader("Measurement Summary")

        numeric_df = df.select_dtypes(
            include=np.number
        )

        if not numeric_df.empty:

            st.dataframe(
                numeric_df.describe(),
                use_container_width=True
            )

        st.subheader("Leaf Area Graph")

        if "Leaf Area" in df.columns:

            fig, ax = plt.subplots(
                figsize=(10, 4)
            )

            ax.plot(
                df.index + 1,
                df["Leaf Area"],
                marker="o"
            )

            ax.set_xlabel(
                "Measurement Number"
            )

            ax.set_ylabel(
                "Leaf Area (mm²)"
            )

            ax.set_title(
                "Leaf Area Measurements"
            )

            ax.grid(True)

            st.pyplot(fig)

            plt.close(fig)

        csv_data = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download CSV",
            data=csv_data,
            file_name="AgriPheno_Research_Data.csv",
            mime="text/csv"
        )

        excel_buffer = io.BytesIO()

        with pd.ExcelWriter(
            excel_buffer,
            engine="openpyxl"
        ) as writer:

            df.to_excel(
                writer,
                index=False,
                sheet_name="Leaf Data"
            )

        st.download_button(
            "Download Excel",
            data=excel_buffer.getvalue(),
            file_name="AgriPheno_Research_Data.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        if st.button(
            "Clear Research Data"
        ):

            st.session_state.measurements = []

            st.rerun()


# =========================================================
# AI REPORT PAGE
# =========================================================

elif page == "AI Report":

    st.title("🤖 AI Agronomic Report")

    st.write(
        "Generate an interpretation of your recorded "
        "phenotyping measurements."
    )

    api_key = st.text_input(
        "Groq API Key",
        type="password"
    )

    if st.session_state.measurements:

        df = pd.DataFrame(
            st.session_state.measurements
        )

        st.dataframe(
            df,
            use_container_width=True
        )

        if st.button(
            "Generate AI Report",
            type="primary"
        ):

            if not api_key:

                st.error(
                    "Please enter your Groq API key."
                )

            else:

                try:

                    client = OpenAI(
                        api_key=api_key,
                        base_url=(
                            "https://api.groq.com/openai/v1"
                        )
                    )

                    prompt = f"""
                    You are an agricultural plant phenotyping
                    research assistant.

                    Analyze the following leaf measurements:

                    {df.to_string(index=False)}

                    Prepare a scientific report containing:

                    1. Summary of measurements
                    2. Leaf morphological interpretation
                    3. Variation among observations
                    4. Possible agronomic implications
                    5. Limitations of image-based measurements
                    6. Recommendations for further validation

                    Important:
                    Do not claim that DGCI is SPAD.
                    Do not infer actual chlorophyll concentration.
                    Do not invent experimental results.
                    Clearly distinguish measurements from hypotheses.
                    """

                    with st.spinner(
                        "Generating report..."
                    ):

                        response = (
                            client.chat.completions.create(
                                model="openai/gpt-oss-20b",
                                messages=[
                                    {
                                        "role": "user",
                                        "content": prompt
                                    }
                                ],
                                temperature=0.2
                            )
                        )

                    report = (
                        response.choices[0]
                        .message.content
                    )

                    st.subheader(
                        "Generated Research Report"
                    )

                    st.markdown(report)

                    st.download_button(
                        "Download Report",
                        data=report,
                        file_name="AgriPheno_AI_Report.txt",
                        mime="text/plain"
                    )

                except Exception as e:

                    st.error(
                        f"AI report error: {e}"
                    )

    else:

        st.info(
            "First perform leaf analysis to generate research data."
        )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;color:#91AA99;">
        AgriPheno Pro | Digital Plant Phenotyping
        <br>
        Image-based research support tool
    </div>
    """,
    unsafe_allow_html=True
)