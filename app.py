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
    page_title="Assignment 3 Final Report — Pretrained CNN Comparison",
    page_icon="📊",
    layout="wide",
)

CLASS_NAMES = ["rock", "paper", "scissors"]
IMG_SIZE = (224, 224)

WEIGHTS_CANDIDATES = [
    os.getenv("MODEL_WEIGHTS_PATH", "").strip(),
    "weights/mobilenetv2_rps_best.keras",
    "weights/mobilenetv2_best.keras",
    "checkpoints/mobilenetv2_rps_best.keras",
    "mobilenetv2_rps_best.keras",
]
DEFAULT_WEIGHTS_PATH = next(
    (p for p in WEIGHTS_CANDIDATES if p and os.path.exists(p)),
    "weights/mobilenetv2_rps_best.keras",
)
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
            "Place mobilenetv2_rps_best.keras in 'weights/' or set MODEL_URL in Secrets."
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


def annotate_prediction(pil_img: Image.Image, label: str, confidence: float) -> Image.Image:
    annotated = pil_img.copy().convert("RGB")
    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size
    banner_h = max(36, int(h * 0.12))
    draw.rectangle([0, 0, w, banner_h], fill=(20, 40, 80))
    text = f"Prediction: {label.upper()} ({confidence:.1%})"
    draw.text((12, max(8, banner_h // 4)), text, fill=(255, 255, 255))
    return annotated


def render_charts_from_df(comp_df: pd.DataFrame):
    label_col = "Architecture" if "Architecture" in comp_df.columns else comp_df.columns[0]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    x = np.arange(len(comp_df))
    w = 0.35

    if "Accuracy" in comp_df.columns and "F1-Score (macro)" in comp_df.columns:
        axes[0, 0].bar(x - w / 2, comp_df["Accuracy"], w, label="Accuracy")
        axes[0, 0].bar(x + w / 2, comp_df["F1-Score (macro)"], w, label="Macro F1")
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(comp_df[label_col])
        axes[0, 0].set_ylim(0.85, 1.0)
        axes[0, 0].set_ylabel("Score")
        axes[0, 0].set_title("Test Accuracy & Macro F1-Score")
        axes[0, 0].legend()
        axes[0, 0].grid(True, axis="y", alpha=0.3)

    if "Model Size (MB)" in comp_df.columns:
        axes[0, 1].bar(comp_df[label_col], comp_df["Model Size (MB)"], color="teal")
        axes[0, 1].set_ylabel("MB")
        axes[0, 1].set_title("Saved Checkpoint Size (MB)")
        axes[0, 1].grid(True, axis="y", alpha=0.3)

    if "Inference (ms/img)" in comp_df.columns:
        axes[1, 0].bar(comp_df[label_col], comp_df["Inference (ms/img)"], color="darkorange")
        axes[1, 0].set_ylabel("ms / image")
        axes[1, 0].set_title("Inference Latency (ms/image)")
        axes[1, 0].grid(True, axis="y", alpha=0.3)

    if "Total Train Time (s)" in comp_df.columns:
        axes[1, 1].bar(comp_df[label_col], comp_df["Total Train Time (s)"], color="slateblue")
        axes[1, 1].set_ylabel("Seconds (s)")
        axes[1, 1].set_title("Total Training Time (FE + FT)")
        axes[1, 1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    return fig


def build_markdown_report(comp_df: pd.DataFrame | None) -> str:
    table_md = (
        comp_df.to_markdown(index=False)
        if comp_df is not None and not comp_df.empty
        else "_Attach comparison_results.csv to include measured metrics._"
    )
    return f"""# Assignment 3 Final Report: Comparative Evaluation of Four Pretrained Deep Learning Architectures

## 1. Problem Statement and Objectives
- Compare **VGG16**, **ResNet50**, **MobileNetV2**, and **EfficientNetB0** on the three-class **Rock-Paper-Scissors** (`rock`, `paper`, `scissors`) dataset under identical training, preprocessing, augmentation, seed (`42`), batch size (`32`), and evaluation conditions.
- Adapt ImageNet-pretrained Keras Applications backbones (`weights="imagenet"`, `include_top=False`) with `GlobalAveragePooling2D`, `Dropout(0.3)`, and `Dense(3, activation="softmax")`.
- Perform frozen-backbone feature extraction (`15` epochs, `lr=1e-4`) followed by selective upper-backbone fine-tuning (`8` epochs, `lr=1e-5`).

## 2. Dataset and Leakage-Free Split Protocol
- **Dataset:** TensorFlow Datasets `rock_paper_scissors` (`rock`, `paper`, `scissors`).
- **Split:** Official `train` split divided into **80% training** (`train[:80%]`) and **20% validation** (`train[80%:]`), keeping the official `test` split strictly isolated until final evaluation.

## 3. Quantitative Results (`comparison_results`)
{table_md}

## 4. Key Comparison & Deployment Findings
- **Highest Accuracy & Macro F1:** `VGG16` (0.9435 accuracy, 0.9421 macro F1) and `ResNet50` (0.9409 accuracy, 0.9404 macro F1) lead classification accuracy, sharing the exact same ranking order (`VGG16 > ResNet50 > MobileNetV2 > EfficientNetB0`).
- **Fastest Inference:** `ResNet50` achieved the lowest inference time (`10.884 ms/img`, `91.88 img/s`) and highest macro precision (`0.9498`), with the largest checkpoint size (`158.84 MB`).
- **Longest Training Time:** `VGG16` took longest (`922.32 s` total: `613.46 s` FE + `308.86 s` FT), while `MobileNetV2` trained fastest (`803.01 s`).
- **Smallest Model & Edge Recommendation:** `MobileNetV2` has the smallest parameter count (`2,261,827`) and file size (`19.63 MB`) with `0.9194` accuracy, `0.9179` macro F1, and `12.177 ms/img` (`82.12 img/s`), making it ideal for resource-constrained and web deployment.
- **Test Set Isolation & Fairness:** Keeping `test` separate prevents leakage; minor run-to-run variation can arise from hardware contention, parallel GPU non-determinism, and differences in backbone depth and unfrozen layers.
"""


with st.sidebar:
    st.title("Assignment 3 Report")
    section = st.radio(
        "Sections",
        [
            "Final Report",
            "Results & Plots",
            "Unseen-Image Demo",
            "Deliverables Checklist",
        ],
    )
    st.divider()
    weights_input = st.text_input("Checkpoint Path", value=DEFAULT_WEIGHTS_PATH)
    plots_dir_input = st.text_input("Plots Directory", value=PLOTS_DIR)
    conf_threshold = st.slider("Confidence Warning Threshold", 0.10, 0.99, 0.60, 0.05)

comp_df, results_path = load_comparison_results()

if section == "Final Report":
    st.title("Comparative Evaluation of Four Pretrained Deep Learning Architectures for Image Classification")
    st.caption("Assignment 3 Final Report • Dataset: Rock-Paper-Scissors (TFDS) • Models: VGG16, ResNet50, MobileNetV2, EfficientNetB0")

    st.download_button(
        label="Download Report (Markdown)",
        data=build_markdown_report(comp_df).encode("utf-8"),
        file_name="assignment3_final_report.md",
        mime="text/markdown",
    )

    st.header("1. Problem Statement and Objectives")
    st.markdown(
        """
        This report presents a controlled comparison of four ImageNet-pretrained convolutional neural network (CNN)
        architectures—**VGG16**, **ResNet50**, **MobileNetV2**, and **EfficientNetB0**—for three-class hand-gesture
        classification (`rock`, `paper`, `scissors`) on the **Rock-Paper-Scissors** dataset. All models are trained and
        evaluated using the same split protocol, `224 × 224 × 3` RGB input resolution, batch size (`32`), random seed
        (`42`), training-only augmentation policy, two-stage transfer learning schedule, and held-out test set so that
        differences reflect model architecture and fine-tuning rather than experimental inconsistencies.
        """
    )

    st.header("2. Dataset Description and Split Protocol")
    st.markdown(
        """
        - **Dataset:** TensorFlow Datasets `rock_paper_scissors` (`rock`, `paper`, `scissors`).
        - **Split Protocol:** Official `train` split divided into **80% training** (`train[:80%]`) and **20% validation** (`train[80%:]`), with the official `test` split held out completely for final evaluation and unseen-image testing.
        """
    )

    st.subheader("Table 1: Dataset Split & Class Distribution")
    table1_df = pd.DataFrame(
        {
            "Class": ["rock", "paper", "scissors", "Total"],
            "Train (80% of train)": [672, 672, 672, 2016],
            "Validation (20% of train)": [168, 168, 168, 504],
            "Test (Official Held-Out)": [124, 124, 124, 372],
            "Total Images": [964, 964, 964, 2892],
        }
    )
    st.dataframe(table1_df, use_container_width=True, hide_index=True)

    st.header("3. Methodology and Training Configuration")
    st.markdown(
        """
        - **Preprocessing & Head:** Images resized to `224 × 224 × 3` (`float32`), passed through each model's native Keras `preprocess_input`, with `include_top=False`, `weights="imagenet"`, `GlobalAveragePooling2D`, `Dropout(0.3)`, and `Dense(3, activation="softmax")`.
        - **Training Augmentation (Train Only):** `RandomFlip("horizontal")`, `RandomRotation(0.15)`, `RandomZoom(0.15)`, and `RandomTranslation(0.10, 0.10)` with seed `42`.
        - **Stage 1 (Feature Extraction):** Backbone frozen (`15` epochs, `Adam` at `lr=1e-4`, `batch_size=32`, `categorical_crossentropy`).
        - **Stage 2 (Fine-Tuning):** Best FE weights loaded; upper backbone layers unfrozen (`-4` VGG16, `-20` ResNet50, `-25` MobileNetV2, `-20` EfficientNetB0) and trained for `8` epochs with `Adam` at `lr=1e-5`.
        """
    )

    st.subheader("Table 2: Training Configuration Summary")
    table2_df = pd.DataFrame(
        {
            "Architecture": ["VGG16", "ResNet50", "MobileNetV2", "EfficientNetB0"],
            "Input / Batch / Seed": ["224×224×3 / 32 / 42"] * 4,
            "Optimizer & Loss": ["Adam / categorical_crossentropy"] * 4,
            "Feature Extraction": ["15 epochs @ lr=1e-4"] * 4,
            "Fine-Tuning": [
                "8 epochs @ lr=1e-5 (last 4 layers)",
                "8 epochs @ lr=1e-5 (last 20 layers)",
                "8 epochs @ lr=1e-5 (last 25 layers)",
                "8 epochs @ lr=1e-5 (last 20 layers)",
            ],
            "Augmentation (Train Only)": ["H-Flip, Rot(0.15), Zoom(0.15), Shift(0.10)"] * 4,
        }
    )
    st.dataframe(table2_df, use_container_width=True, hide_index=True)

    st.header("4. Experimental Results")
    if comp_df is not None and not comp_df.empty:
        st.caption(f"Loaded from `{results_path}`")
        st.subheader("Table 3: Final Test Metrics")
        t3_cols = [
            c
            for c in [
                "Architecture",
                "Accuracy",
                "Precision (macro)",
                "Recall (macro)",
                "F1-Score (macro)",
                "ROC-AUC (macro OVR)",
            ]
            if c in comp_df.columns
        ]
        st.dataframe(comp_df[t3_cols], use_container_width=True, hide_index=True)

        st.subheader("Table 4: Computational & Timing Comparison")
        t4_cols = [
            c
            for c in [
                "Architecture",
                "Total Params",
                "Trainable Params (FT)",
                "Model Size (MB)",
                "FE Time (s)",
                "FT Time (s)",
                "Total Train Time (s)",
                "Inference (ms/img)",
                "Throughput (img/s)",
            ]
            if c in comp_df.columns
        ]
        st.dataframe(comp_df[t4_cols], use_container_width=True, hide_index=True)
        st.pyplot(render_charts_from_df(comp_df), clear_figure=True)
    else:
        st.info("Place `comparison_results.csv` in the repository root to display measured metrics.")

    st.header("5. Analysis, Discussion & Conclusion")
    st.markdown(
        """
        - **Accuracy & Macro F1 Ranking:** `VGG16` achieved the highest test accuracy (`0.9435`) and macro F1-score (`0.9421`), followed closely by `ResNet50` (`0.9409` accuracy, `0.9404` macro F1), `MobileNetV2` (`0.9194` accuracy, `0.9179` macro F1), and `EfficientNetB0` (`0.9167` accuracy, `0.9138` macro F1). The rankings by accuracy and macro F1 match across all four architectures.
        - **Speed vs. Accuracy & Footprint:** `ResNet50` delivered the fastest inference (`10.884 ms/img`, `91.88 img/s`) and highest macro precision (`0.9498`), but had the largest model size (`158.84 MB`). `MobileNetV2` balanced `0.9194` accuracy and `0.9179` macro F1 with `12.177 ms/img` (`82.12 img/s`) and a compact `19.63 MB` checkpoint (`2.26M` total parameters).
        - **Training Time & Smallest Model:** `VGG16` had the longest total training time (`922.32 s`: `613.46 s` FE + `308.86 s` FT), while `MobileNetV2` trained fastest (`803.01 s`) and had the smallest parameter count (`2,261,827`) and checkpoint size (`19.63 MB`).
        - **Test Set Isolation & Fairness:** Keeping the official `test` split separate from training, augmentation tuning, epoch selection, and model selection prevents leakage. Minor timing and metric variations can stem from shared hardware load, parallel GPU kernel non-determinism, and backbone-specific depth/unfreezing structure.
        - **Conclusion:** All four pretrained models performed strongly (`91.67%`–`94.35%` test accuracy; `0.9994`–`1.0000` macro ROC-AUC), with `VGG16` and `ResNet50` leading peak accuracy and `MobileNetV2` offering the best lightweight option for deployment.
        """
    )

elif section == "Results & Plots":
    st.title("Comparison Tables & Saved Plots")
    if comp_df is not None and not comp_df.empty:
        st.subheader("`comparison_results` Table")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download comparison_results.csv",
            data=comp_df.to_csv(index=False).encode("utf-8"),
            file_name="comparison_results.csv",
            mime="text/csv",
        )
        label_col = "Architecture" if "Architecture" in comp_df.columns else comp_df.columns[0]
        num_cols = [c for c in comp_df.select_dtypes(include=[np.number]).columns if c != label_col]
        if num_cols:
            metric_sel = st.selectbox("Select Metric", num_cols)
            st.bar_chart(comp_df.set_index(label_col)[[metric_sel]])
        st.pyplot(render_charts_from_df(comp_df), clear_figure=True)

    st.divider()
    st.subheader(f"Saved Plots (`{plots_dir_input}/`)")
    plot_files = list_saved_plots(plots_dir_input)
    if plot_files:
        for i in range(0, len(plot_files), 2):
            cols = st.columns(2)
            for j, p_file in enumerate(plot_files[i : i + 2]):
                with cols[j]:
                    st.image(Image.open(p_file), caption=os.path.basename(p_file), use_container_width=True)
    else:
        st.info(f"No plot images found in `{plots_dir_input}/`.")

elif section == "Unseen-Image Demo":
    st.title("Unseen-Image Prediction Demo (≥ 5 Images)")
    st.write("Upload **at least 5 previously unseen images** (`rock`, `paper`, or `scissors`) to test the fine-tuned model.")

    try:
        model = load_trained_model(weights_input, MODEL_URL)
        st.success(f"Loaded model: `{model.name}` from `{weights_input}`")
    except Exception as err:
        st.error(str(err))
        st.stop()

    uploaded_files = st.file_uploader(
        "Upload unseen images (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        if len(uploaded_files) < 5:
            st.info(f"Uploaded {len(uploaded_files)} image(s). Upload at least 5 unseen images for a complete demo.")

        rows = []
        for idx, u_file in enumerate(uploaded_files):
            orig = Image.open(u_file).convert("RGB")
            resized = orig.resize(IMG_SIZE)
            inp = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)
            probs = model.predict(inp, verbose=0)[0]
            p_idx = int(np.argmax(probs))
            p_label = CLASS_NAMES[p_idx]
            p_conf = float(probs[p_idx])
            annot = annotate_prediction(orig, p_label, p_conf)

            st.divider()
            st.subheader(f"Image {idx + 1}: {u_file.name}")
            c1, c2, c3 = st.columns([1, 1, 1.2])
            with c1:
                st.image(orig, caption="Original Image", use_container_width=True)
            with c2:
                st.image(annot, caption="Predicted Output", use_container_width=True)
                b = io.BytesIO()
                annot.save(b, format="PNG")
                st.download_button(
                    "Download Annotated Image",
                    data=b.getvalue(),
                    file_name=f"pred_{os.path.splitext(u_file.name)[0]}.png",
                    mime="image/png",
                    key=f"dl_{idx}_{u_file.name}",
                )
            with c3:
                st.metric("Predicted Class", p_label.upper(), f"{p_conf:.2%} confidence")
                if p_conf < conf_threshold:
                    st.warning("Low confidence prediction.")
                st.bar_chart(
                    pd.DataFrame({"Class": CLASS_NAMES, "Probability": [float(x) for x in probs]}).set_index("Class")
                )

            rows.append(
                {
                    "Filename": u_file.name,
                    "Predicted Class": p_label,
                    "Confidence": round(p_conf, 4),
                    "P(rock)": round(float(probs[0]), 4),
                    "P(paper)": round(float(probs[1]), 4),
                    "P(scissors)": round(float(probs[2]), 4),
                }
            )

        st.divider()
        pred_df = pd.DataFrame(rows)
        st.dataframe(pred_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Predictions CSV",
            data=pred_df.to_csv(index=False).encode("utf-8"),
            file_name="unseen_predictions.csv",
            mime="text/csv",
        )

elif section == "Deliverables Checklist":
    st.title("Assignment 3 Deliverables Checklist")
    checklist_df = pd.DataFrame(
        {
            "Deliverable": [
                "Notebook / Python source code (fixed seed 42, split, FE + FT, evaluation)",
                "Saved model checkpoints (.keras) for all 4 architectures or storage links",
                "comparison_results.csv / .xlsx with all measured metrics",
                "Required plots (learning curves, accuracy/F1, size/latency) & confusion matrices",
                "Concise report (~4–6 pages) & demo on ≥ 5 previously unseen images",
            ],
            "Status in App": [
                "Included in training notebook / repo",
                "mobilenetv2_rps_best.keras supported in app (large files via external link)",
                "Loaded" if comp_df is not None else "Pending file upload",
                f"{len(list_saved_plots(plots_dir_input))} plot(s) in '{plots_dir_input}/' + generated charts",
                "Full report & ≥ 5 unseen-image uploader ready",
            ],
        }
    )
    st.dataframe(checklist_df, use_container_width=True, hide_index=True)