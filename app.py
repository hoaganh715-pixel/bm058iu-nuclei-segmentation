import io
import sys
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tifffile
from skimage.color import label2rgb

# Resolve project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PKG_DIR = ROOT_DIR / "model_package"
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(MODEL_PKG_DIR))

from measure_function import measure
from nuclei_inference import FIXED_SETTINGS, load_model, run_inference


st.set_page_config(
    page_title="Nuclei Segmentation & Evaluation App",
    page_icon="🔬",
    layout="wide",
)


@st.cache_resource
def get_cached_model(weights_path: str):
    """Load and cache the trained NucleiUNet model across Streamlit reruns."""
    return load_model(weights_path=weights_path)


def read_uploaded_tiff_or_image(uploaded_file) -> np.ndarray:
    """Load an uploaded TIFF (e.g., uint16 0-4095) or PNG/JPG image into a 2D array."""
    file_bytes = uploaded_file.getvalue()
    filename = uploaded_file.name.lower()

    if filename.endswith((".tif", ".tiff")):
        arr = tifffile.imread(io.BytesIO(file_bytes))
    else:
        buf = np.frombuffer(file_bytes, dtype=np.uint8)
        arr = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)

    if arr is None:
        raise ValueError(f"Unable to decode uploaded file: {uploaded_file.name}")

    if arr.ndim == 3:
        arr = arr[..., 0] if arr.shape[-1] <= 4 else arr[0]
    return arr


def read_local_2d_array(file_path: Path) -> np.ndarray:
    """Safely read a local 2D image or integer label mask on Windows paths with Unicode characters."""
    path_str = str(file_path)
    if path_str.lower().endswith((".tif", ".tiff")):
        arr = tifffile.imread(path_str)
    else:
        buf = np.fromfile(path_str, dtype=np.uint8)
        arr = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)

    if arr is None:
        raise ValueError(f"Unable to read file: {path_str}")

    if arr.ndim == 3:
        arr = arr[..., 0] if arr.shape[-1] <= 4 else arr[0]
    return arr


def find_shared_reference_mask(img_path: Path, labels_dir: Path) -> Path | None:
    """Find the shared reference-label PNG/TIF matching an image from condition A or B."""
    if not labels_dir.exists():
        return None
    stem = img_path.stem
    for ext in (".png", ".tif", ".tiff", ".npy"):
        candidate = labels_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    for ext in (".png", ".tif", ".tiff"):
        matches = list(labels_dir.rglob(f"{stem}{ext}"))
        if matches:
            return matches[0]
    return None


def list_all_160_public_scenes(dataset_dir: Path) -> list[dict]:
    """Index all 160 public scenes across Train A (60), Train B (60), Val A (20), Val B (20)."""
    groups = [
        ("train", "A", "Train A"),
        ("train", "B", "Train B"),
        ("validation", "A", "Validation A"),
        ("validation", "B", "Validation B"),
    ]
    valid_exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
    catalog = []

    for split_folder, condition, group_label in groups:
        images_dir = dataset_dir / split_folder / "images" / condition
        labels_dir = dataset_dir / split_folder / "labels"
        if not images_dir.exists():
            continue

        for img_path in sorted(images_dir.iterdir()):
            if img_path.suffix.lower() in valid_exts:
                ref_path = find_shared_reference_mask(img_path, labels_dir)
                catalog.append(
                    {
                        "display_name": f"[{group_label}] {img_path.name}",
                        "group": group_label,
                        "split": split_folder,
                        "condition": condition,
                        "image_name": img_path.name,
                        "image_path": img_path,
                        "label_path": ref_path,
                    }
                )
    return catalog


def to_uint8_rgb(img_rgb: np.ndarray) -> np.ndarray:
    """Convert float [0, 1] or uint8 RGB array to uint8 [0, 255]."""
    arr = np.asarray(img_rgb)
    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if arr.max() <= 1.0 else 1.0
        return np.clip(arr * scale, 0, 255).astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def render_comparison_figure(
    results: dict,
    ref_mask: np.ndarray | None = None,
    show_ids: bool = True,
):
    """
    Render visual comparison:
    - Normalized Input
    - Reference Labels (when available) or Foreground Probability
    - Numbered Watershed Overlay (with count derived from positive IDs)
    """
    pred_mask = np.asarray(results["pred_mask"], dtype=np.int32)
    pred_count = int(len(np.unique(pred_mask[pred_mask > 0])))

    if ref_mask is not None:
        ref_count = int(len(np.unique(ref_mask[ref_mask > 0])))
        ref_rgb = label2rgb(ref_mask, image=results["norm_image"], bg_label=0, alpha=0.35)

        fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
        axes[0].imshow(results["norm_image"], cmap="gray")
        axes[0].set_title("1. Input Image (Normalized)")
        axes[0].axis("off")

        axes[1].imshow(ref_rgb)
        axes[1].set_title(f"2. Reference Labels (Count: {ref_count})")
        axes[1].axis("off")

        axes[2].imshow(results["overlay_image"])
        axes[2].set_title(f"3. Numbered Overlay (Predicted Count: {pred_count})")
        axes[2].axis("off")
        overlay_ax = axes[2]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))  # Tăng chiều ngang figsize nếu đang để nhỏ (vd: 12)

        axes[0].imshow(norm_img, cmap="gray")
        axes[0].set_title("1. Input Image (Normalized)", fontsize=12, fontweight="bold", pad=10)
        axes[0].axis("off")

        axes[1].imshow(ref_rgb)
        axes[1].set_title(f"2. Reference Labels (Count: {ref_count})", fontsize=12, fontweight="bold", pad=10)
        axes[1].axis("off")

        axes[2].imshow(overlay_rgb)
        axes[2].set_title(f"3. Numbered Overlay (Pred: {pred_count})", fontsize=12, fontweight="bold", pad=10)
        axes[2].axis("off")

        # Giãn khoảng cách giữa 3 hình để không bao giờ bị đè chữ
        plt.tight_layout(pad=2.0)
        st.pyplot(fig, use_container_width=True)

    if show_ids:
        for cell in results["cells_info"]:
            overlay_ax.text(
                cell["Center_X"],
                cell["Center_Y"],
                str(cell["ID"]),
                color="white",
                fontsize=7,
                ha="center",
                va="center",
                weight="bold",
            )

    plt.tight_layout()
    return fig


def run_all_160_batch_evaluation(
    model,
    device,
    catalog: list[dict],
    settings: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run batch evaluation across all 160 public scenes using the active settings."""
    per_image_rows = []
    progress_bar = st.progress(0, text="Evaluating 160 public scenes...")

    total = len(catalog)
    for idx, item in enumerate(catalog, start=1):
        raw_img = read_local_2d_array(item["image_path"])
        res = run_inference(
            model=model,
            device=device,
            raw_image=raw_img,
            threshold_scale=settings["threshold_scale"],
            min_size=settings["min_size"],
            peak_min_dist=settings["peak_min_dist"],
            peak_thresh=settings["peak_thresh"],
        )
        pred_mask = np.asarray(res["pred_mask"], dtype=np.int32)

        row = {
            "Split_Condition": item["group"],
            "Split": item["split"],
            "Condition": item["condition"],
            "Image": item["image_name"],
        }

        if item["label_path"] is not None and item["label_path"].exists():
            ref_mask = read_local_2d_array(item["label_path"]).astype(np.int64)
            n_ref = int(len(np.unique(ref_mask[ref_mask > 0])))
            pred_count, abs_err, obj_f1, fg_dice = measure(ref_mask, pred_mask)
            row.update(
                {
                    "Reference_Count": n_ref,
                    "Predicted_Count": int(pred_count),
                    "Abs_Count_Error": int(abs_err),
                    "Object_F1": round(float(obj_f1), 4),
                    "Foreground_Dice": round(float(fg_dice), 4),
                }
            )
        else:
            pred_count = int(len(np.unique(pred_mask[pred_mask > 0])))
            row.update(
                {
                    "Reference_Count": np.nan,
                    "Predicted_Count": pred_count,
                    "Abs_Count_Error": np.nan,
                    "Object_F1": np.nan,
                    "Foreground_Dice": np.nan,
                }
            )

        per_image_rows.append(row)
        progress_bar.progress(idx / total, text=f"Evaluated {idx}/{total}: {item['display_name']}")

    progress_bar.empty()
    df_details = pd.DataFrame(per_image_rows)

    summary_rows = []
    for group_label in ["Train A", "Train B", "Validation A", "Validation B"]:
        df_g = df_details[df_details["Split_Condition"] == group_label]
        if df_g.empty:
            continue
        summary_rows.append(
            {
                "Split_Condition": group_label,
                "Image_Count": int(len(df_g)),
                "Total_Reference_Count": int(df_g["Reference_Count"].sum()),
                "Total_Predicted_Count": int(df_g["Predicted_Count"].sum()),
                "Summed_Abs_Count_Error": int(df_g["Abs_Count_Error"].sum()),
                "Mean_Object_F1": round(float(df_g["Object_F1"].mean()), 4),
                "Mean_Foreground_Dice": round(float(df_g["Foreground_Dice"].mean()), 4),
            }
        )

    df_summary = pd.DataFrame(summary_rows)
    return df_summary, df_details


def reset_to_fixed_settings():
    """Callback to reset all controls back to the official FIXED_SETTINGS."""
    st.session_state["ctrl_threshold_scale"] = float(FIXED_SETTINGS["threshold_scale"])
    st.session_state["ctrl_min_size"] = int(FIXED_SETTINGS["min_size"])
    st.session_state["ctrl_peak_min_dist"] = int(FIXED_SETTINGS["peak_min_dist"])
    st.session_state["ctrl_peak_thresh"] = float(FIXED_SETTINGS["peak_thresh"])


def main():
    st.title("🔬 Nuclei Instance Segmentation & Quantitative Evaluation")
    st.markdown(
        "Interactive pipeline for 16-bit TIFF fluorescence microscopy segmentation, "
        "single-scene scoring, and full 160-scene public benchmark evaluation."
    )

    # Initialize session state for controls and batch score tracking
    if "ctrl_threshold_scale" not in st.session_state:
        reset_to_fixed_settings()
    if "batch_eval_cache" not in st.session_state:
        st.session_state["batch_eval_cache"] = None

    # Load model
    weights_path = str(MODEL_PKG_DIR / "unet_nuclei.pt")
    if not Path(weights_path).exists():
        st.error(f"Model weights not found at: `{weights_path}`")
        st.stop()

    model, device = get_cached_model(weights_path)

    # ==========================================================================
    # SIDEBAR: BASELINE CONTROLS & RECORDED SETTINGS
    # ==========================================================================
    st.sidebar.header("⚙️ Pipeline Controls")
    st.sidebar.caption(f"Model Device: **{str(device).upper()}** | Architecture: **NucleiUNet (base_ch=24)**")

    # Three baseline controls + distance peak threshold
    threshold_scale = st.sidebar.slider(
        "1. Foreground Threshold Scale",
        min_value=0.50,
        max_value=1.50,
        step=0.05,
        key="ctrl_threshold_scale",
        help="Scales the 0.50 foreground probability cutoff.",
    )
    min_size = st.sidebar.slider(
        "2. Minimum Nucleus Area (px)",
        min_value=5,
        max_value=200,
        step=5,
        key="ctrl_min_size",
        help="Removes small debris components below this area.",
    )
    peak_min_dist = st.sidebar.slider(
        "3. Watershed Peak Min Distance (px)",
        min_value=2,
        max_value=25,
        step=1,
        key="ctrl_peak_min_dist",
        help="Minimum pixel separation between watershed seed centers.",
    )
    peak_thresh = st.sidebar.slider(
        "4. Distance Peak Threshold",
        min_value=0.05,
        max_value=0.80,
        step=0.05,
        key="ctrl_peak_thresh",
        help="Minimum normalized distance-transform height to seed a nucleus.",
    )

    show_ids = st.sidebar.checkbox("Show Cell IDs on Overlay", value=True)
    st.sidebar.button("Reset to Official Fixed Settings", on_click=reset_to_fixed_settings, use_container_width=True)

    current_settings = {
        "threshold_scale": float(threshold_scale),
        "min_size": int(min_size),
        "peak_min_dist": int(peak_min_dist),
        "peak_thresh": float(peak_thresh),
    }

    # Record active settings clearly in sidebar
    st.sidebar.markdown("---")
    st.sidebar.subheader("📌 Recorded Active Settings")
    is_official_fixed = current_settings == FIXED_SETTINGS
    if is_official_fixed:
        st.sidebar.success("Synced with Official Notebook & Batch Fixed Settings")
    else:
        st.sidebar.warning("Custom settings active (differs from `FIXED_SETTINGS`)")
    st.sidebar.json(current_settings)

    # ==========================================================================
    # SECTION 1: TIFF LOADING, INPUT, LABELS, OVERLAY & SELECTED-IMAGE SCORES
    # ==========================================================================
    st.header("1. Scene Inspection & Selected-Image Evaluation")

    dataset_dir = ROOT_DIR / "dataset"
    public_catalog = list_all_160_public_scenes(dataset_dir)

    src_col1, src_col2 = st.columns([1, 2])
    with src_col1:
        source_mode = st.radio(
            "Image Input Source:",
            ["Select from 160 Public Scenes", "Upload TIFF / Image File"],
        )

    raw_image = None
    ref_mask = None
    selected_label = "uploaded_scene"
    ref_upload = None

    with src_col2:
        if source_mode == "Select from 160 Public Scenes":
            if not public_catalog:
                st.error("No public scenes found under `dataset/train` or `dataset/validation`.")
                st.stop()
            display_options = [item["display_name"] for item in public_catalog]
            chosen_display = st.selectbox("Choose Scene (Train A/B or Validation A/B):", display_options)
            chosen_item = next(item for item in public_catalog if item["display_name"] == chosen_display)

            raw_image = read_local_2d_array(chosen_item["image_path"])
            selected_label = f"{chosen_item['split']}_{chosen_item['condition']}_{chosen_item['image_path'].stem}"
            if chosen_item["label_path"] is not None and chosen_item["label_path"].exists():
                ref_mask = read_local_2d_array(chosen_item["label_path"]).astype(np.int64)
        else:
            up_col1, up_col2 = st.columns(2)
            with up_col1:
                uploaded_img = st.file_uploader(
                    "Upload Input TIFF / Image (.tif, .tiff, .png, .jpg)",
                    type=["tif", "tiff", "png", "jpg", "jpeg"],
                )
            with up_col2:
                ref_upload = st.file_uploader(
                    "Optional Reference-Label PNG/TIF (for scoring)",
                    type=["png", "tif", "tiff"],
                )

            if uploaded_img is not None:
                raw_image = read_uploaded_tiff_or_image(uploaded_img)
                selected_label = Path(uploaded_img.name).stem
            if ref_upload is not None:
                ref_mask = read_uploaded_tiff_or_image(ref_upload).astype(np.int64)

    if raw_image is None:
        st.info("Select a scene from the 160 public images or upload a 16-bit TIFF image to begin.")
        st.stop()

    # Run inference on selected scene using current settings
    results = run_inference(
        model=model,
        device=device,
        raw_image=raw_image,
        threshold_scale=current_settings["threshold_scale"],
        min_size=current_settings["min_size"],
        peak_min_dist=current_settings["peak_min_dist"],
        peak_thresh=current_settings["peak_thresh"],
    )

    pred_mask = np.asarray(results["pred_mask"], dtype=np.int32)
    # Derive count strictly from positive integer IDs
    pred_count = int(len(np.unique(pred_mask[pred_mask > 0])))

    # Selected-Image Metrics & Scores
    if ref_mask is not None and ref_mask.shape == pred_mask.shape:
        ref_count = int(len(np.unique(ref_mask[ref_mask > 0])))
        eval_pred_count, abs_err, obj_f1, fg_dice = measure(ref_mask, pred_mask)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Reference Count", f"{ref_count}")
        m2.metric("Predicted Count", f"{eval_pred_count}", delta=f"{eval_pred_count - ref_count:+d}")
        m3.metric("Abs Count Error", f"{abs_err}")
        m4.metric("Object F1 (IoU ≥ 0.5)", f"{obj_f1:.4f}")
        m5.metric("Foreground Dice", f"{fg_dice:.4f}")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Count (Positive IDs)", f"{pred_count}")
        m2.metric("Image Shape", f"{raw_image.shape[0]} × {raw_image.shape[1]}")
        m3.metric("Input Dtype / Range", f"{raw_image.dtype} ({int(raw_image.min())}–{int(raw_image.max())})")

    # Visual comparison: Input, Reference Labels, and Numbered Overlay
    fig = render_comparison_figure(results, ref_mask=ref_mask, show_ids=show_ids)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # Downloads for selected image: Mask (.tif), Overlay (.png), and Per-Cell Table (.csv)
    dl_c1, dl_c2, dl_c3 = st.columns(3)

    tif_buf = io.BytesIO()
    tifffile.imwrite(tif_buf, pred_mask.astype(np.uint16))
    dl_c1.download_button(
        label="⬇️ Download Predicted Label Mask (.tif)",
        data=tif_buf.getvalue(),
        file_name=f"{selected_label}_pred_mask.tif",
        mime="image/tiff",
        use_container_width=True,
    )

    overlay_u8 = to_uint8_rgb(results["overlay_image"])
    _, png_buf = cv2.imencode(".png", cv2.cvtColor(overlay_u8, cv2.COLOR_RGB2BGR))
    dl_c2.download_button(
        label="⬇️ Download Numbered Overlay (.png)",
        data=png_buf.tobytes(),
        file_name=f"{selected_label}_numbered_overlay.png",
        mime="image/png",
        use_container_width=True,
    )

    df_cells = pd.DataFrame(results["cells_info"])
    dl_c3.download_button(
        label="⬇️ Download Detected Nuclei Coordinates (.csv)",
        data=df_cells.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{selected_label}_cells.csv",
        mime="text/csv",
        use_container_width=True,
    )

    with st.expander("View Detected Nucleus IDs, Centroids & Areas"):
        st.dataframe(df_cells, use_container_width=True, height=240)

    # ==========================================================================
    # SECTION 2: BATCH SCORES FOR ALL 160 PUBLIC IMAGES + OUTDATED SCORE FLAGGING
    # ==========================================================================
    st.markdown("---")
    st.header("2. Batch Evaluation Across All 160 Public Images")

    # Pre-load existing report from disk if present and cache is empty
    default_details_csv = ROOT_DIR / "results" / "all_160_public_images_scores.csv"
    default_summary_csv = ROOT_DIR / "results" / "summary_evaluation_by_split.csv"
    if (
        st.session_state["batch_eval_cache"] is None
        and default_details_csv.exists()
        and default_summary_csv.exists()
    ):
        st.session_state["batch_eval_cache"] = {
            "summary": pd.read_csv(default_summary_csv),
            "details": pd.read_csv(default_details_csv),
            "settings": dict(FIXED_SETTINGS),
            "timestamp": "Loaded from results/ (Official Fixed Settings)",
        }

    run_col, info_col = st.columns([1, 3])
    with run_col:
        run_batch_clicked = st.button(
            "🚀 Run Batch Evaluation (160 Images)",
            type="primary",
            use_container_width=True,
        )

    if run_batch_clicked:
        if not public_catalog:
            st.error("Cannot run batch evaluation: `dataset/` public images not found.")
        else:
            df_summary, df_details = run_all_160_batch_evaluation(
                model=model,
                device=device,
                catalog=public_catalog,
                settings=current_settings,
            )
            st.session_state["batch_eval_cache"] = {
                "summary": df_summary,
                "details": df_details,
                "settings": dict(current_settings),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }

    cache = st.session_state["batch_eval_cache"]
    if cache is None:
        st.info("Click **Run Batch Evaluation (160 Images)** to compute scores for Train A, Train B, Validation A, and Validation B.")
    else:
        recorded_batch_settings = cache["settings"]
        is_outdated = recorded_batch_settings != current_settings

        with info_col:
            if is_outdated:
                st.error(
                    "⚠️ **OUTDATED SCORES:** The batch scores displayed below were computed with "
                    f"`{recorded_batch_settings}`, which differs from your current sidebar controls "
                    f"`{current_settings}`. Click **Run Batch Evaluation (160 Images)** to refresh."
                )
            else:
                st.success(
                    f"✅ **UP-TO-DATE SCORES:** Computed at `{cache['timestamp']}` using active settings "
                    f"`{recorded_batch_settings}`."
                )

        st.subheader("Summary by Split & Condition (Official Leaderboard Format)")
        st.dataframe(cache["summary"], use_container_width=True, hide_index=True)

        st.subheader("Per-Image Scores (All 160 Public Scenes)")
        st.dataframe(cache["details"], use_container_width=True, height=320, hide_index=True)

        b_dl1, b_dl2 = st.columns(2)
        b_dl1.download_button(
            label="⬇️ Download Summary by Split & Condition (.csv)",
            data=cache["summary"].to_csv(index=False).encode("utf-8-sig"),
            file_name="summary_evaluation_by_split.csv",
            mime="text/csv",
            use_container_width=True,
        )
        b_dl2.download_button(
            label="⬇️ Download All 160 Public Images Scores (.csv)",
            data=cache["details"].to_csv(index=False).encode("utf-8-sig"),
            file_name="all_160_public_images_scores.csv",
            mime="text/csv",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()