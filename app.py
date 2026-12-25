import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from openai import OpenAI

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
    HAS_IMAGE_CLICK = True
except ImportError:
    HAS_IMAGE_CLICK = False

st.set_page_config(
    page_title="AgriPheno Pro | Leaf Morphometry",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top left, #0f241d 0%, #070c12 55%, #05080d 100%);
        color: #eef6f2;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1915 0%, #081018 100%);
        border-right: 1px solid rgba(52, 211, 153, 0.18);
    }
    h1, h2, h3 {
        color: #34d399 !important;
        letter-spacing: -0.02em;
    }
    .hero-banner {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(14, 116, 144, 0.12));
        border: 1px solid rgba(52, 211, 153, 0.30);
        border-radius: 16px;
        padding: 18px 22px;
        margin-bottom: 16px;
    }
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 14px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

groq_api_key = os.environ.get("GROQ_API_KEY", "")
client = (
    OpenAI(api_key=groq_api_key, base_url="https://api.groq.com/openai/v1")
    if groq_api_key
    else None
)

st.sidebar.title("🌿 AgriPheno Pro")
st.sidebar.caption("Trifoliate Leaf & Field Phenotyping")
st.sidebar.markdown("---")

app_mode = st.sidebar.radio(
    "Workspace",
    [
        "1. Leaf Analysis & Morphometry",
        "2. Canopy Cover & PAI / LAI",
        "3. Field Data Logger & AI Report",
    ],
)

st.sidebar.markdown("### Calibration")
ref_span_cm = st.sidebar.number_input(
    "Reference Span (cm)", min_value=1.0, max_value=100.0, value=12.0, step=0.5
)
auto_marker_scale = st.sidebar.checkbox("Auto-detect outer markers", value=True)
exclude_halo = st.sidebar.checkbox("Exclude Petiole lime halo & badge", value=True)
perimeter_mode = st.sidebar.selectbox(
    "Perimeter Basis",
    ["Outer Contours Only", "Outer + Inner Holes"],
)
include_all_leaflets = st.sidebar.checkbox(
    "Include all touching/nearby leaflets (trifoliate)", value=True
)


def detect_outer_marker_span_px(bgr_img):
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    cx, cy = w * 0.5, h * 0.5
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    bw = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centers = []
    min_side = min(h, w) * 0.025
    max_side = min(h, w) * 0.14
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if min_side <= cw <= max_side and min_side <= ch <= max_side:
            ratio = cw / float(ch)
            if (
                0.7 <= ratio <= 1.4
                and np.hypot((x + cw / 2) - cx, (y + ch / 2) - cy) > min(h, w) * 0.15
            ):
                centers.append((x + cw / 2.0, y + ch / 2.0))
    if len(centers) >= 4:
        pts = np.array(centers, dtype=np.float32)
        dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        vals = dists[dists > 0]
        return float(np.percentile(vals, 85)), len(centers)
    return None, 0


def segment_leaf_boundary(bgr_img, remove_halo=True, click_xy=None, trifoliate=True):
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    mask = (
        (h_ch >= 26)
        & (h_ch <= 95)
        & (s_ch >= 40)
        & (v_ch >= 30)
        & (v_ch <= 225)
    ).astype(np.uint8) * 255

    if remove_halo:
        halo = (
            (h_ch >= 22) & (h_ch <= 48) & (s_ch >= 115) & (v_ch >= 180)
        ).astype(np.uint8) * 255
        halo = cv2.dilate(halo, np.ones((9, 9), np.uint8), iterations=1)
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(halo))

        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        badge = (gray > 205).astype(np.uint8) * 255
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(badge))

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    valid = [i for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] >= 120]
    if not valid:
        return np.zeros_like(mask)

    # If the user clicked on the photo, isolate ONLY the clicked leaf (and nearby leaflets if trifoliate)
    if click_xy is not None:
        cx, cy = int(click_xy[0]), int(click_xy[1])
        h, w = mask.shape
        cx = max(0, min(w - 1, cx))
        cy = max(0, min(h - 1, cy))

        target_label = int(labels[cy, cx])
        if target_label not in valid:
            # Find nearest valid leaf component to the click point
            target_label = min(
                valid,
                key=lambda i: np.hypot(centroids[i][0] - cx, centroids[i][1] - cy),
            )

        if trifoliate:
            tx, ty = centroids[target_label]
            max_dist = min(h, w) * 0.28
            keep = [
                i
                for i in valid
                if np.hypot(centroids[i][0] - tx, centroids[i][1] - ty) <= max_dist
            ]
        else:
            keep = [target_label]
    else:
        keep = valid

    return np.isin(labels, keep).astype(np.uint8) * 255


def analyze_leaf(bgr_img, cm_per_px, perim_mode, click_xy=None):
    mask = segment_leaf_boundary(
        bgr_img,
        remove_halo=exclude_halo,
        click_xy=click_xy,
        trifoliate=include_all_leaflets,
    )
    annotated = bgr_img.copy()

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if contours:
        # Draw crisp boundary strictly along the leaf edges
        cv2.drawContours(annotated, contours, -1, (0, 255, 170), 3)

    pixel_area = float(np.sum(mask > 0))
    if contours and hierarchy is not None:
        if perim_mode == "Outer Contours Only":
            outer_idx = [i for i, row in enumerate(hierarchy[0]) if row[3] == -1]
            pixel_perim = float(sum(cv2.arcLength(contours[i], True) for i in outer_idx))
        else:
            pixel_perim = float(sum(cv2.arcLength(c, True) for c in contours))
    else:
        pixel_perim = 0.0

    ys, xs = np.where(mask > 0)
    if len(xs) > 0:
        rect = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
        (_, _), (rw, rh), _ = rect
        length_cm = max(rw, rh) * cm_per_px
        width_cm = min(rw, rh) * cm_per_px
    else:
        length_cm = width_cm = 0.0

    area_cm2 = pixel_area * (cm_per_px**2)
    perim_cm = pixel_perim * cm_per_px

    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    H = hsv[:, :, 0].astype(float) / 180.0
    S = hsv[:, :, 1].astype(float) / 255.0
    V = hsv[:, :, 2].astype(float) / 255.0
    dgci = ((H - 0.167) / 0.167 + (1.0 - S) + (1.0 - V)) / 3.0
    leaf_bool = mask > 0
    mean_dgci = float(np.mean(dgci[leaf_bool])) if np.any(leaf_bool) else 0.0
    dgci_pct = mean_dgci * 100.0
    est_spad = max(15.0, min(65.0, dgci_pct * 0.9 + 10.0))

    return annotated, {
        "Leaf Area (cm²)": round(area_cm2, 2),
        "Leaf Perimeter (cm)": round(perim_cm, 2),
        "Length (cm)": round(length_cm, 2),
        "Width (cm)": round(width_cm, 2),
        "DGCI": round(mean_dgci, 4),
        "DGCI (%)": round(dgci_pct, 1),
        "Estimated SPAD": round(est_spad, 1),
    }


def to_png_bytes(bgr_img):
    ok, buf = cv2.imencode(".png", bgr_img)
    return buf.tobytes() if ok else b""


if "active_img" not in st.session_state:
    st.session_state["active_img"] = None
if "active_img_id" not in st.session_state:
    st.session_state["active_img_id"] = None
if "selected_leaf" not in st.session_state:
    st.session_state["selected_leaf"] = False
if "click_xy" not in st.session_state:
    st.session_state["click_xy"] = None
if "records" not in st.session_state:
    st.session_state["records"] = []

if app_mode == "1. Leaf Analysis & Morphometry":
    st.markdown(
        """
        <div class="hero-banner">
            <h1 style="margin:0;">🌿 Leaf Analysis & Morphometry Suite</h1>
            <p style="margin:6px 0 0 0;color:#cbd5e1;">Upload or capture a leaf photo, then <strong>click on the leaf</strong> to outline its exact boundary and reveal measurements.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    source_mode = st.radio("Select Source", ["Live", "Photo"], horizontal=True)
    captured = None
    if source_mode == "Live":
        captured = st.camera_input("Take live leaf photo")
    else:
        captured = st.file_uploader(
            "Choose photo from gallery", type=["jpg", "jpeg", "png", "webp"]
        )

    if captured is not None:
        img_id = f"{source_mode}_{captured.name}_{len(captured.getvalue())}"
        if st.session_state["active_img_id"] != img_id:
            raw_bytes = np.asarray(bytearray(captured.getvalue()), dtype=np.uint8)
            decoded = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            if decoded is not None:
                st.session_state["active_img"] = decoded
                st.session_state["active_img_id"] = img_id
                # Reset results until the user clicks on the new photo
                st.session_state["selected_leaf"] = False
                st.session_state["click_xy"] = None

    img = st.session_state["active_img"]
    if img is None:
        st.info("Select **Live** to capture a leaf or **Photo** to choose an existing image from your gallery.")
    elif not st.session_state["selected_leaf"]:
        st.warning("👆 **Click directly on the leaf in the photo below** to draw the boundary marker and calculate measurements.")
        rgb_preview = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if HAS_IMAGE_CLICK:
            coords = streamlit_image_coordinates(rgb_preview, key=f"pick_{st.session_state['active_img_id']}")
            if coords is not None:
                st.session_state["click_xy"] = (coords["x"], coords["y"])
                st.session_state["selected_leaf"] = True
                st.rerun()
        else:
            st.image(rgb_preview, caption="Uploaded Photo (Waiting for your click)", use_container_width=True)
            if st.button("✅ Click / Analyze This Leaf", use_container_width=True):
                h, w = img.shape[:2]
                st.session_state["click_xy"] = (w // 2, h // 2)
                st.session_state["selected_leaf"] = True
                st.rerun()
    else:
        detected_span_px, marker_count = (
            detect_outer_marker_span_px(img) if auto_marker_scale else (None, 0)
        )
        h, w = img.shape[:2]
        fallback_span_px = min(h, w) * 0.73
        span_px = detected_span_px if detected_span_px else fallback_span_px
        cm_per_px = ref_span_cm / max(span_px, 1.0)

        annotated, metrics = analyze_leaf(
            img, cm_per_px, perimeter_mode, click_xy=st.session_state["click_xy"]
        )

        col_img, col_stats = st.columns([1.25, 1])
        with col_img:
            st.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                caption="Leaf Edge Boundary Marker",
                use_container_width=True,
            )
            btn_c1, btn_c2 = st.columns(2)
            png_bytes = to_png_bytes(annotated)
            if png_bytes:
                btn_c1.download_button(
                    "💾 Save to Gallery / Downloads",
                    data=png_bytes,
                    file_name="agripheno_leaf_boundary.png",
                    mime="image/png",
                    use_container_width=True,
                )
            if btn_c2.button("🔄 Pick Another Point", use_container_width=True):
                st.session_state["selected_leaf"] = False
                st.session_state["click_xy"] = None
                st.rerun()

        with col_stats:
            st.subheader("Telemetry & Measurements")
            scale_src = "Auto Markers" if detected_span_px else "Image Ratio Ref"
            st.caption(f"Markers: {marker_count} | Scale: {cm_per_px:.4f} cm/px ({scale_src})")

            m1, m2 = st.columns(2)
            m1.metric("Leaf Area", f"{metrics['Leaf Area (cm²)']:.2f} cm²")
            m2.metric("Leaf Perimeter", f"{metrics['Leaf Perimeter (cm)']:.2f} cm")

            m3, m4 = st.columns(2)
            m3.metric(
                "Leaf Length × Width",
                f"{metrics['Length (cm)']:.2f} × {metrics['Width (cm)']:.2f} cm",
            )
            m4.metric(
                "Dark Green Color Index",
                f"{metrics['DGCI']:.4f} ({metrics['DGCI (%)']:.1f}%)",
            )

            st.metric("Estimated SPAD Chlorophyll", f"{metrics['Estimated SPAD']:.1f}")

            if st.button("📌 Log Measurement to Session", use_container_width=True):
                st.session_state["records"].append({"Source": source_mode, **metrics})
                st.success("Measurement logged.")

elif app_mode == "2. Canopy Cover & PAI / LAI":
    st.title("🌾 Canopy Cover & LAI Inversion")
    img = st.session_state["active_img"]
    if img is None:
        st.info("Capture or upload a leaf/canopy image in **Leaf Analysis & Morphometry** first.")
    else:
        crop_type = st.selectbox(
            "Crop Type", ["Maize", "Wheat", "Rice", "Soybean / Cotton", "Sugarcane"]
        )
        k_map = {"Maize": 0.5, "Wheat": 0.45, "Rice": 0.5, "Soybean / Cotton": 0.6, "Sugarcane": 0.55}
        k_val = st.slider("Extinction Coefficient (k)", 0.1, 1.0, k_map[crop_type], 0.05)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        cover_pct = (np.sum(thresh == 255) / gray.size) * 100.0
        gap_frac = max(0.01, min(0.99, 1.0 - cover_pct / 100.0))
        lai = -np.log(gap_frac) / k_val

        c1, c2, c3 = st.columns(3)
        c1.metric("Canopy Cover", f"{cover_pct:.2f}%")
        c2.metric("Gap Fraction", f"{gap_frac:.3f}")
        c3.metric("Estimated LAI / PAI", f"{lai:.2f}")

else:
    st.title("📊 Field Data Logger & AI Report")
    if st.session_state["records"]:
        df = pd.DataFrame(st.session_state["records"])
        st.dataframe(df, use_container_width=True)
        st.download_button(
            "⬇️ Export CSV Log",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="agripheno_records.csv",
            mime="text/csv",
        )
    else:
        st.info("No logged measurements yet.")

    if st.button("Generate AI Agronomic Report"):
        if not client:
            st.warning("GROQ_API_KEY not configured; showing baseline agronomic guidance.")
            st.info(
                "Verify reference marker span in cm before pooling plot-level leaf area; "
                "compare SPAD estimates against a calibrated meter for nitrogen top-dressing."
            )
        else:
            summary = st.session_state["records"][-1] if st.session_state["records"] else {}
            prompt = f"Provide concise agronomic nitrogen and canopy guidance for this record: {summary}"
            try:
                res = client.responses.create(input=prompt, model="openai/gpt-oss-20b")
                st.write(res.output_text)
            except Exception as exc:
                st.error(f"API Error: {exc}")
