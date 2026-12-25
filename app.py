
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import io
import math
from datetime import datetime
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from openai import OpenAI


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

ARUCO_MARKER_IDS = [0, 1, 2, 3]
ARUCO_DICT_ID = (
    cv2.aruco.DICT_4X4_50
    if hasattr(cv2, "aruco")
    else None
)

ARUCO_AVAILABLE = (
    hasattr(cv2, "aruco")
    and ARUCO_DICT_ID is not None
)


# =========================================================
# SESSION STATE
# =========================================================

if "measurements" not in st.session_state:
    st.session_state.measurements = []

if "calibration_data" not in st.session_state:
    st.session_state.calibration_data = None

if "leaf_results" not in st.session_state:
    st.session_state.leaf_results = None

if "canopy_results" not in st.session_state:
    st.session_state.canopy_results = None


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

    return cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )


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
            <div class="metric-value">{value} {unit}</div>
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

    kernel = np.ones(
        (5, 5),
        np.uint8
    )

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

def require_aruco():

    if not ARUCO_AVAILABLE:

        raise RuntimeError(
            "OpenCV ArUco module is unavailable. "
            "Install opencv-contrib-python-headless "
            "instead of opencv-python-headless."
        )


def get_aruco_dictionary():

    require_aruco()

    return cv2.aruco.getPredefinedDictionary(
        ARUCO_DICT_ID
    )


def generate_aruco_marker(marker_id, size_px=200):

    dictionary = get_aruco_dictionary()

    if hasattr(cv2.aruco, "generateImageMarker"):

        marker = cv2.aruco.generateImageMarker(
            dictionary,
            int(marker_id),
            int(size_px)
        )

    else:

        marker = cv2.aruco.drawMarker(
            dictionary,
            int(marker_id),
            int(size_px)
        )

    return marker


# =========================================================
# CALIBRATION BOARD GENERATION
# =========================================================

def generate_calibration_board():

    require_aruco()

    board = np.ones(
        (BOARD_HEIGHT_PX, BOARD_WIDTH_PX),
        dtype=np.uint8
    ) * 255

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

    for marker_id, (x, y) in positions.items():

        marker = generate_aruco_marker(
            marker_id,
            marker_size
        )

        board[
            y:y + marker_size,
            x:x + marker_size
        ] = marker

    return board


# =========================================================
# CALIBRATION BOARD PDF GENERATION
# =========================================================

def create_calibration_pdf():

    board = generate_calibration_board()

    pdf_buffer = io.BytesIO()

    page_width = BOARD_WIDTH_MM * mm
    page_height = BOARD_HEIGHT_MM * mm

    pdf = canvas.Canvas(
        pdf_buffer,
        pagesize=(page_width, page_height)
    )

    image_buffer = io.BytesIO()

    Image.fromarray(board).save(
        image_buffer,
        format="PNG"
    )

    image_buffer.seek(0)

    pdf.drawImage(
        ImageReader(image_buffer),
        0,
        0,
        width=page_width,
        height=page_height
    )

    pdf.showPage()

    pdf.save()

    pdf_buffer.seek(0)

    return pdf_buffer.getvalue()

# =========================================================
# ARUCO DETECTOR
# =========================================================

def detect_aruco_markers(image):

    require_aruco()

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    dictionary = get_aruco_dictionary()

    if hasattr(cv2.aruco, "DetectorParameters"):

        parameters = cv2.aruco.DetectorParameters()

    else:

        parameters = cv2.aruco.DetectorParameters_create()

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

    x, y = positions[int(marker_id)]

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

    detected_ids = set()

    for i, marker_id in enumerate(ids):

        marker_id = int(marker_id)

        if marker_id not in ARUCO_MARKER_IDS:
            continue

        if marker_id in detected_ids:
            continue

        detected_ids.add(marker_id)

        detected = corners[i].reshape(
            4, 2
        )

        expected = get_expected_marker_corners(
            marker_id
        )

        source_points.extend(detected)

        destination_points.extend(expected)

    if len(detected_ids) != 4:

        missing = sorted(
            set(ARUCO_MARKER_IDS) - detected_ids
        )

        return (
            None,
            None,
            f"چاروں markers ضروری ہیں۔ Missing IDs: {missing}"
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

        return (
            None,
            None,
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

    if contour is None or cv2.contourArea(contour) <= 0:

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

    # Pixel to millimetre conversion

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

        mean_h = float(
            np.mean(selected_pixels[:, 0])
        )

        mean_s = float(
            np.mean(selected_pixels[:, 1])
        )

        mean_v = float(
            np.mean(selected_pixels[:, 2])
        )

        h_norm = mean_h / 179.0

        s_norm = mean_s / 255.0

        v_norm = mean_v / 255.0

        dgci = (
            (
                (h_norm - 60.0) / 60.0
                +
                (1.0 - s_norm)
                +
                (1.0 - v_norm)
            ) / 3.0
        )

    else:

        mean_h = 0.0
        mean_s = 0.0
        mean_v = 0.0
        dgci = 0.0

    # Yellow tissue detection

    yellow_mask = cv2.inRange(
        hsv,
        np.array([15, 40, 40]),
        np.array([35, 255, 255])
    )

    # Brown tissue detection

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

    # Results dictionary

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
            mean_h,
            2
        ),

        "Mean Saturation": round(
            mean_s,
            2
        ),

        "Mean Brightness": round(
            mean_v,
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

    green_pixels = np.count_nonzero(mask)

    canopy_cover = (
        green_pixels / total_pixels
    ) * 100

    gap_fraction = (
        1 - green_pixels / total_pixels
    )

    # Simplified optical PAI estimate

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
            round(float(optical_pai), 3)
            if optical_pai is not None
            else None
        )
    }

    return results, mask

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

            ax.set_xlabel("Measurement Number")
            ax.set_ylabel("Leaf Area (mm²)")
            ax.set_title("Leaf Area Measurements")
            ax.grid(True)

            st.pyplot(fig)
            plt.close(fig)

        # CSV DOWNLOAD

        csv_data = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download CSV",
            data=csv_data,
            file_name="AgriPheno_Research_Data.csv",
            mime="text/csv"
        )

        # EXCEL DOWNLOAD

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
            "⬇️ Download Excel",
            data=excel_buffer.getvalue(),
            file_name="AgriPheno_Research_Data.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        if st.button("Clear Research Data"):

            st.session_state.measurements = []
            st.session_state.leaf_results = None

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
                        base_url="https://api.groq.com/openai/v1"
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
                        "⬇️ Download Report",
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
