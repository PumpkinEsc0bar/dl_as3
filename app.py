import io
import os
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw

st.set_page_config(
    page_title="Rock-Paper-Scissors Classifier",
    page_icon="✊",
    layout="wide",
)

CLASS_NAMES = ["rock", "paper", "scissors"]
IMG_SIZE = (224, 224)
DEFAULT_WEIGHTS_PATH = os.getenv("MODEL_WEIGHTS_PATH", "weights/mobilenetv2_best.keras")
MODEL_URL = os.getenv("MODEL_URL", "").strip()
PLOTS_DIR = os.getenv("PLOTS_DIR", "plots")

RESULTS_CANDIDATES = [
    os.getenv("COMPARISON_RESULTS_PATH", "comparison_results.csv"),
    "comparison_results.csv",
    "comparison_results.xlsx",
    "results/comparison_results.csv",
    "results/comparison_results.xlsx",
]


@st.cache_resource
def load_trained_model(weights_path: str, model_url: str):
    if not os.path.exists(weights_path) and model_url:
        os.makedirs(os.path.dirname(weights_path) or ".", exist_ok=True)
        urllib.request.urlretrieve(model_url, weights_path)

    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Model checkpoint not found at '{weights_path}'. "
            "Add your fine-tuned .keras file to 'weights/' or set MODEL_URL in app secrets."
        )
    return tf.keras.models.load_model(weights_path)


@st.cache_data
def load_comparison_results():
    for path in RESULTS_CANDIDATES:
        if path and os.path.exists(path):
            if path.lower().endswith(".xlsx"):
                return pd.read_excel(path), path
            return pd.read_csv(path), path
    return None, None


@st.cache_data
def list_saved_plots(plots_dir: str):
    if not os.path.isdir(plots_dir):
        return []
    return sorted(
        [
            os.path.join(plots_dir, fname)
            for fname in os.listdir(plots_dir)
            if fname.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
        ]
    )


def build_summary_plots(comp_df: pd.DataFrame, label_col: str):
    figs = []

    # Accuracy & Macro F1 bar plot if available
    metric_cols = [c for c in ["Accuracy", "Macro F1"] if c in comp_df.columns]
    if metric_cols:
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(comp_df))
        width = 0.35 if len(metric_cols) == 2 else 0.5
        for i, col in enumerate(metric_cols):
            offset = (i - (len(metric_cols) - 1) / 2) * width
            ax.bar(x + offset, comp_df[col], width, label=col)
        ax.set_xticks(x)
        ax.set_xticklabels(comp_df[label_col])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title("Test Accuracy & Macro F1 Comparison")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        figs.append(fig)

    # Size & Inference latency bar plot if available
    perf_cols = [c for c in ["Size (MB)", "Inference (ms/image)"] if c in comp_df.columns]
    if len(perf_cols) == 2:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ax1.bar(comp_df[label_col], comp_df["Size (MB)"])
        ax1.set_title("Saved Model Size (MB)")
        ax1.set_ylabel("MB")
        ax1.grid(True, axis="y", alpha=0.3)

        ax2.bar(comp_df[label_col], comp_df["Inference (ms/image)"])
        ax2.set_title("Inference Time (ms/image)")
        ax2.set_ylabel("ms / image")
        ax2.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        figs.append(fig)

    return figs


def annotate_prediction(pil_img: Image.Image, label: str, confidence: float) -> Image.Image:
    annotated = pil_img.copy().convert("RGB")
    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size
    banner_h = max(36, int(h * 0.12))
    draw.rectangle([0, 0, w, banner_h], fill=(20, 40, 80))
    text = f"Prediction: {label.upper()} ({confidence:.1%})"
    draw.text((12, max(8, banner_h // 4)), text, fill=(255, 255, 255))
    return annotated


st.title("Rock-Paper-Scissors Image Classifier")
st.write(
    "Classify **rock**, **paper**, and **scissors** hand gestures using a fine-tuned "
    "pretrained CNN (`VGG16`, `ResNet50`, `MobileNetV2`, or `EfficientNetB0`) and inspect "
    "comparative evaluation metrics and plots."
)

with st.sidebar:
    st.header("Model Settings")
    weights_input = st.text_input("Checkpoint Path", value=DEFAULT_WEIGHTS_PATH)
    plots_dir_input = st.text_input("Plots Folder", value=PLOTS_DIR)
    conf_threshold = st.slider("Confidence Warning Threshold", 0.10, 0.99, 0.60, 0.05)
    st.caption(
        "224×224 RGB input with embedded architecture preprocessing and 3-class softmax head."
    )

tab_predict, tab_compare, tab_plots = st.tabs(
    ["Image Classification", "Comparison Results", "Evaluation Plots"]
)

with tab_predict:
    try:
        model = load_trained_model(weights_input, MODEL_URL)
        st.sidebar.success(f"Loaded model: `{model.name}`")
    except Exception as err:
        st.error(str(err))
        st.stop()

    uploaded_files = st.file_uploader(
        "Upload one or more unseen images (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        summary_rows = []

        for idx, uploaded_file in enumerate(uploaded_files):
            orig_img = Image.open(uploaded_file).convert("RGB")
            resized_img = orig_img.resize(IMG_SIZE)
            img_array = np.asarray(resized_img, dtype=np.float32)
            batch_input = np.expand_dims(img_array, axis=0)

            probs = model.predict(batch_input, verbose=0)[0]
            pred_idx = int(np.argmax(probs))
            pred_label = CLASS_NAMES[pred_idx]
            pred_conf = float(probs[pred_idx])

            annotated_img = annotate_prediction(orig_img, pred_label, pred_conf)

            st.divider()
            st.subheader(f"Image {idx + 1}: {uploaded_file.name}")
            col1, col2, col3 = st.columns([1, 1, 1.2])

            with col1:
                st.image(orig_img, caption="Original Image", use_container_width=True)

            with col2:
                st.image(annotated_img, caption="Predicted Output", use_container_width=True)
                img_buf = io.BytesIO()
                annotated_img.save(img_buf, format="PNG")
                st.download_button(
                    label="Download Annotated Image",
                    data=img_buf.getvalue(),
                    file_name=f"pred_{os.path.splitext(uploaded_file.name)[0]}.png",
                    mime="image/png",
                    key=f"dl_{idx}_{uploaded_file.name}",
                )

            with col3:
                st.metric("Predicted Class", pred_label.upper(), f"{pred_conf:.2%} confidence")
                if pred_conf < conf_threshold:
                    st.warning("Low confidence prediction — try clearer lighting or framing.")

                prob_df = pd.DataFrame(
                    {"Class": CLASS_NAMES, "Probability": [float(p) for p in probs]}
                ).set_index("Class")
                st.bar_chart(prob_df)

            summary_rows.append(
                {
                    "Filename": uploaded_file.name,
                    "Predicted Class": pred_label,
                    "Confidence": round(pred_conf, 4),
                    "P(rock)": round(float(probs[0]), 4),
                    "P(paper)": round(float(probs[1]), 4),
                    "P(scissors)": round(float(probs[2]), 4),
                }
            )

        st.divider()
        st.subheader("Batch Prediction Summary")
        summary_df = pd.DataFrame(summary_rows)
        st.dataframe(summary_df, use_container_width=True)
        st.download_button(
            label="Download Predictions CSV",
            data=summary_df.to_csv(index=False).encode("utf-8"),
            file_name="rps_predictions.csv",
            mime="text/csv",
        )

with tab_compare:
    st.subheader("Architecture Comparison (`comparison_results`)")
    comp_df, loaded_path = load_comparison_results()

    if comp_df is None or comp_df.empty:
        st.info(
            "No `comparison_results.csv` or `comparison_results.xlsx` found yet. "
            "Add your results file from Colab to the repository to display the benchmark table."
        )
    else:
        st.caption(f"Loaded results from `{loaded_path}`")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        label_col = "Model" if "Model" in comp_df.columns else comp_df.columns[0]
        numeric_cols = [
            c for c in comp_df.select_dtypes(include=[np.number]).columns if c != label_col
        ]

        if numeric_cols:
            selected_metric = st.selectbox("Select Metric to Visualize", numeric_cols)
            st.bar_chart(comp_df.set_index(label_col)[[selected_metric]])

        st.download_button(
            label="Download Comparison Results (CSV)",
            data=comp_df.to_csv(index=False).encode("utf-8"),
            file_name="comparison_results.csv",
            mime="text/csv",
        )

with tab_plots:
    st.subheader("Training, Evaluation & Confusion Matrix Plots")
    plot_files = list_saved_plots(plots_dir_input)

    if plot_files:
        for i in range(0, len(plot_files), 2):
            cols = st.columns(2)
            for j, plot_path in enumerate(plot_files[i : i + 2]):
                with cols[j]:
                    img = Image.open(plot_path)
                    st.image(img, caption=os.path.basename(plot_path), use_container_width=True)
    else:
        st.info(
            f"No saved plot images found in `{plots_dir_input}/`. "
            "Upload `plots/*.png` from Colab to display learning curves and confusion matrices."
        )

    comp_df, loaded_path = load_comparison_results()
    if comp_df is not None and not comp_df.empty:
        st.divider()
        st.subheader("Generated Summary Plots From `comparison_results`")
        label_col = "Model" if "Model" in comp_df.columns else comp_df.columns[0]
        for fig in build_summary_plots(comp_df, label_col):
            st.pyplot(fig, clear_figure=True)