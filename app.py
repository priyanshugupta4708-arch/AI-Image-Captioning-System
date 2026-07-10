from __future__ import annotations

import html
import json

import streamlit as st
import streamlit.components.v1 as components

from caption import MODEL_NAME, generate_captions
from utils import build_caption_download, validate_and_open_image


st.set_page_config(
    page_title="AI Image Captioning System",
    page_icon="assets/logo.png",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def load_css() -> None:
    with open("css/style.css", "r", encoding="utf-8") as css_file:
        st.markdown(f"<style>{css_file.read()}</style>", unsafe_allow_html=True)


def render_hero() -> None:
    st.markdown(
        """
        <section class="hero">
          <div class="eyebrow">BLIP Vision-Language AI</div>
          <h1>AI Image Captioning System</h1>
          <p>
            Upload an image and generate polished, human-like captions with a pretrained
            Hugging Face vision-language model. Built as a production-grade portfolio
            project for AI engineering interviews.
          </p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_metrics(metadata, result=None) -> None:
    inference_time = f"{result.inference_time:.2f}s" if result else "Ready"
    confidence = f"{result.confidence:.1f}%" if result else "Pending"
    device = result.device if result else "Auto"
    st.markdown(
        f"""
        <div class="metric-grid">
          <div class="metric"><span>Resolution</span><strong>{metadata.width} x {metadata.height}</strong></div>
          <div class="metric"><span>Image Size</span><strong>{metadata.size_mb:.2f} MB</strong></div>
          <div class="metric"><span>Inference</span><strong>{inference_time}</strong></div>
          <div class="metric"><span>Confidence</span><strong>{confidence}</strong></div>
          <div class="metric"><span>Format</span><strong>{metadata.format}</strong></div>
          <div class="metric"><span>Model</span><strong>{MODEL_NAME}</strong></div>
          <div class="metric"><span>Device</span><strong>{device}</strong></div>
          <div class="metric"><span>AI Status</span><strong>Online</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_caption_result(result, metadata) -> None:
    primary_caption = result.captions[0]
    caption_payload = html.escape(json.dumps(primary_caption), quote=True)
    st.markdown(
        f"""
        <div class="caption-card">
          <div class="status-pill">Caption generated successfully</div>
          <p class="caption-text">"{primary_caption}"</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if len(result.captions) > 1:
        st.markdown("#### Alternative captions")
        for index, caption in enumerate(result.captions[1:], start=2):
            st.info(f"{index}. {caption}")

    col_copy, col_download, col_reset = st.columns([1, 1, 1])
    with col_copy:
        components.html(
            f"""
            <button
              style="width:100%;height:44px;border:0;border-radius:8px;background:linear-gradient(90deg,#31d6c7,#ffb454);color:#071014;font-weight:800;cursor:pointer;"
              onclick='navigator.clipboard.writeText({caption_payload}); this.innerText="Copied"; setTimeout(() => this.innerText="Copy Caption", 1400);'
            >
              Copy Caption
            </button>
            """,
            height=54,
        )
    with col_download:
        download_text = build_caption_download(primary_caption, metadata, result.model_name, result.inference_time)
        st.download_button(
            "Download Caption",
            data=download_text,
            file_name="ai_image_caption.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with col_reset:
        if st.button("Reset", use_container_width=True):
            st.session_state.clear()
            st.rerun()


def render_about_sections() -> None:
    st.markdown('<h2 class="section-title">How It Works</h2>', unsafe_allow_html=True)
    step_one, step_two, step_three = st.columns(3)
    with step_one:
        st.markdown('<div class="step"><strong>1. Upload</strong><br>Select a JPG, PNG, or WEBP image.</div>', unsafe_allow_html=True)
    with step_two:
        st.markdown('<div class="step"><strong>2. Analyze</strong><br>BLIP extracts visual context from the image.</div>', unsafe_allow_html=True)
    with step_three:
        st.markdown('<div class="step"><strong>3. Caption</strong><br>The model generates natural English captions.</div>', unsafe_allow_html=True)

    st.markdown('<h2 class="section-title">About Project</h2>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="glass-card">
          This project demonstrates practical AI engineering skills: model integration,
          Streamlit product design, image validation, error handling, Hugging Face
          deployment readiness, and a clean user workflow suitable for resume and
          GitHub portfolio review.
        </div>
        <div class="footer">Built with Python, Streamlit, PyTorch, Transformers, Pillow, and Hugging Face.</div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    load_css()
    render_hero()

    st.markdown("## Generate Caption")
    left, right = st.columns([0.95, 1.05], gap="large")

    with left:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=False,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_file is None:
        with right:
            st.markdown(
                """
                <div class="glass-card">
                  <div class="status-pill">Waiting for image</div>
                  <p style="color:#b7bfd8;line-height:1.7;margin-top:1rem;">
                    Upload an image to preview metadata and generate AI captions.
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        render_about_sections()
        return

    try:
        image, metadata = validate_and_open_image(uploaded_file)
    except ValueError as exc:
        st.error(str(exc), icon="⚠️")
        render_about_sections()
        return

    with left:
        st.image(image, caption="Uploaded image preview", use_column_width=True)

    with right:
        render_metrics(metadata)
        generate_clicked = st.button("Generate Caption", type="primary", use_container_width=True)

        if generate_clicked:
            with st.spinner("Analyzing visual details and generating caption..."):
                try:
                    result = generate_captions(image)
                except RuntimeError as exc:
                    st.error(str(exc), icon="⚠️")
                    render_about_sections()
                    return

            st.balloons()
            render_metrics(metadata, result)
            render_caption_result(result, metadata)

    render_about_sections()


if __name__ == "__main__":
    main()
