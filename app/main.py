"""
Streamlit entry point.
Step 1 scope: API key input, PDF upload, text extraction + preview.
Summarization and chat get wired in in later steps.
"""

import streamlit as st

from config import APP_TITLE, MAX_CHARS_PREVIEW
from core.pdf_loader import extract_text_from_pdf, get_pdf_metadata
from core.summarizer import summarize_paper
from core.llm_client import GrokAPIError


def init_session_state():
    defaults = {
        "grok_api_key": "",
        "pdf_text": "",
        "pdf_name": "",
        "num_pages": 0,
        "chat_history": [],   # will hold {"role": ..., "content": ...} later
        "summary": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_sidebar():
    with st.sidebar:
        st.header("Settings")
        api_key = st.text_input(
            "Grok API Key",
            type="password",
            value=st.session_state.grok_api_key,
            help="Get your key from https://console.x.ai",
        )
        st.session_state.grok_api_key = api_key

        st.divider()
        st.header("Upload Paper")
        uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
        return uploaded_file


def handle_upload(uploaded_file):
    if uploaded_file is None:
        return

    # Avoid re-processing the same file on every Streamlit rerun
    if uploaded_file.name == st.session_state.pdf_name:
        return

    with st.spinner("Extracting text from PDF..."):
        text = extract_text_from_pdf(uploaded_file)
        uploaded_file.seek(0)  # reset stream before reading it again
        meta = get_pdf_metadata(uploaded_file)

    st.session_state.pdf_text = text
    st.session_state.pdf_name = uploaded_file.name
    st.session_state.num_pages = meta["num_pages"]
    st.session_state.chat_history = []  # reset chat when a new doc is loaded
    st.session_state.summary = ""


def render_main():
    st.title(APP_TITLE)

    if not st.session_state.grok_api_key:
        st.info("Enter your Grok API key in the sidebar to get started.")
        return

    if not st.session_state.pdf_text:
        st.info("Upload a PDF in the sidebar to begin.")
        return

    word_count = len(st.session_state.pdf_text.split())
    st.success(
        f"Loaded **{st.session_state.pdf_name}** — "
        f"{st.session_state.num_pages} pages, {word_count:,} words"
    )

    with st.expander("Preview extracted text"):
        preview = st.session_state.pdf_text[:MAX_CHARS_PREVIEW]
        st.text(preview + ("..." if len(st.session_state.pdf_text) > MAX_CHARS_PREVIEW else ""))

    st.divider()
    st.subheader("Summary")

    if st.button("Generate Summary", type="primary"):
        with st.spinner("Asking Grok to summarize the paper..."):
            try:
                st.session_state.summary = summarize_paper(
                    st.session_state.grok_api_key, st.session_state.pdf_text
                )
            except GrokAPIError as e:
                st.error(f"Summarization failed: {e}")

    if st.session_state.summary:
        st.markdown(st.session_state.summary)

    st.divider()
    st.subheader("Chat")
    st.caption("Coming in the next step 🚧")


def main():
    init_session_state()
    uploaded_file = render_sidebar()
    handle_upload(uploaded_file)
    render_main()


if __name__ == "__main__":
    main()