import numpy as np
import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.frequency.fft_analysis import score_fft
from src.frequency.srm_residuals import score_srm
from src.semantic.vanishing_points import score_vanishing_points
from src.semantic.shadow_direction import score_shadow_consistency
from src.semantic.visualizer import draw_vanishing_point_lines, draw_shadow_direction, draw_srm_residual
from src.classifier.predictor import DINOv2Predictor


def _to_bgr(pil_img) -> np.ndarray:
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def _spectrum_plot(spectrum: np.ndarray) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(spectrum, color="#00bfff", linewidth=1.5)
    ax.set_title("Radial FFT Spectrum", fontsize=11)
    ax.set_xlabel("Frequency (px⁻¹)")
    ax.set_ylabel("Magnitude (log)")
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#1a1a2e")
    for item in [ax.title, ax.xaxis.label, ax.yaxis.label]:
        item.set_color("white")
    ax.tick_params(colors="white")
    plt.tight_layout()
    return fig


def analyze_frequency(pil_img):
    img = _to_bgr(pil_img)
    fft_r = score_fft(img)
    srm_r = score_srm(img)
    combined = 0.6 * fft_r["score"] + 0.4 * srm_r["score"]
    label = "⚠️ Likely AI-generated" if combined > 0.5 else "✅ Likely Real"

    srm_rgb = cv2.cvtColor(draw_srm_residual(srm_r["residual"]), cv2.COLOR_BGR2RGB)
    summary = (
        f"**{label}**\n\n"
        f"- FFT artifact score: `{fft_r['score']:.2f}` (GAN upsampling)\n"
        f"- SRM residual score: `{srm_r['score']:.2f}` (VAE decoder trace)\n"
        f"- Combined: `{combined:.2f}`"
    )
    return _spectrum_plot(fft_r["spectrum"]), srm_rgb, summary


def analyze_semantic(pil_img):
    img = _to_bgr(pil_img)
    vp_r = score_vanishing_points(img)
    sh_r = score_shadow_consistency(img)
    combined = 0.5 * vp_r["score"] + 0.5 * sh_r["score"]
    label = "⚠️ Likely AI-generated" if combined > 0.5 else "✅ Likely Real"

    vp_rgb = cv2.cvtColor(
        draw_vanishing_point_lines(img, vp_r["lines"], vp_r["vanishing_points"]),
        cv2.COLOR_BGR2RGB
    )
    sh_rgb = cv2.cvtColor(
        draw_shadow_direction(img.copy(), sh_r["dominant_angle"], sh_r["angle_std"]),
        cv2.COLOR_BGR2RGB
    )
    summary = (
        f"**{label}**\n\n"
        f"- Vanishing points: `{vp_r['score']:.2f}` "
        f"({len(vp_r['vanishing_points'])} VP detected)\n"
        f"- Shadow consistency: `{sh_r['score']:.2f}` "
        f"(light std: {sh_r['angle_std']:.1f}°)\n"
        f"- Combined: `{combined:.2f}`"
    )
    return vp_rgb, sh_rgb, summary


def analyze_dinov2(pil_img):
    if not DINOv2Predictor.is_available():
        return (
            "**DINOv2 model not loaded.**\n\n"
            "Run `notebooks/train_dinov2_colab.ipynb` on Colab, "
            "then place `dinov2_head.pkl` in the `models/` folder."
        )
    img = _to_bgr(pil_img)
    result = DINOv2Predictor().predict(img)
    label = "⚠️ Likely AI-generated" if result["score"] > 0.5 else "✅ Likely Real"
    return (
        f"**{label}**\n\n"
        f"- P(AI-generated): `{result['score']:.3f}`\n"
        f"- P(Real): `{1 - result['score']:.3f}`\n\n"
        "_DINOv2-Small + Logistic Regression, trained on GenImage (SD v1.4 + DALL-E 3)_"
    )


def analyze_all(pil_img):
    img = _to_bgr(pil_img)
    fft_r = score_fft(img)
    srm_r = score_srm(img)
    vp_r = score_vanishing_points(img)
    sh_r = score_shadow_consistency(img)

    freq_score = 0.6 * fft_r["score"] + 0.4 * srm_r["score"]
    sem_score  = 0.5 * vp_r["score"]  + 0.5 * sh_r["score"]

    dino_score = None
    if DINOv2Predictor.is_available():
        dino_score = DINOv2Predictor().predict(img)["score"]

    scores = [freq_score, sem_score] + ([dino_score] if dino_score is not None else [])
    final = float(np.mean(scores))
    label = "⚠️ Likely AI-generated" if final > 0.5 else "✅ Likely Real"

    dino_cell = f"`{dino_score:.2f}`" if dino_score is not None else "_not loaded_"
    return (
        f"## {label}\n\n"
        f"| Method | Score |\n|---|---|\n"
        f"| Frequency (FFT+SRM) | `{freq_score:.2f}` |\n"
        f"| Semantic (VP+Shadow) | `{sem_score:.2f}` |\n"
        f"| DINOv2 classifier | {dino_cell} |\n"
        f"| **Final** | **`{final:.2f}`** |\n\n"
        "_Score > 0.5 → AI-generated_"
    )


with gr.Blocks(title="Forensic AI Image Detector", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Forensic AI Image Detector\nUpload an image and choose your analysis method.")
    image_input = gr.Image(type="pil", label="Input Image")

    with gr.Tabs():
        with gr.Tab("Frequency Analysis"):
            gr.Markdown("Detects GAN upsampling artifacts (FFT) and VAE decoder traces (SRM).")
            btn_freq = gr.Button("Analyze", variant="primary")
            with gr.Row():
                plot_fft = gr.Plot(label="FFT Radial Spectrum")
                img_srm  = gr.Image(label="SRM Residual Map")
            txt_freq = gr.Markdown()
            btn_freq.click(analyze_frequency, inputs=image_input,
                           outputs=[plot_fft, img_srm, txt_freq])

        with gr.Tab("Semantic Analysis"):
            gr.Markdown("Checks geometric consistency (vanishing points) and lighting coherence (shadow direction).")
            btn_sem = gr.Button("Analyze", variant="primary")
            with gr.Row():
                img_vp     = gr.Image(label="Vanishing Points")
                img_shadow = gr.Image(label="Shadow Direction")
            txt_sem = gr.Markdown()
            btn_sem.click(analyze_semantic, inputs=image_input,
                          outputs=[img_vp, img_shadow, txt_sem])

        with gr.Tab("DINOv2 Classifier"):
            gr.Markdown("DINOv2-Small + Logistic Regression trained on GenImage. Most accurate method.")
            btn_dino = gr.Button("Analyze", variant="primary")
            txt_dino = gr.Markdown()
            btn_dino.click(analyze_dinov2, inputs=image_input, outputs=txt_dino)

        with gr.Tab("Synthesis"):
            gr.Markdown("Combines all available methods into a final verdict.")
            btn_all = gr.Button("Run Full Analysis", variant="primary")
            txt_all = gr.Markdown()
            btn_all.click(analyze_all, inputs=image_input, outputs=txt_all)

demo.launch()
