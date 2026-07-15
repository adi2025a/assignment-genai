"""
Handles turning an uploaded PDF (Streamlit UploadedFile) into plain text.
Isolated here so we can later swap in a better extractor (e.g. pdfplumber,
or an OCR fallback for scanned papers) without touching the UI code.
"""

from pypdf import PdfReader


def extract_text_from_pdf(uploaded_file) -> str:
    """
    Extract raw text from an uploaded PDF file-like object.
    Pages are joined with double newlines so paragraph structure
    is roughly preserved.
    """
    reader = PdfReader(uploaded_file)
    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        text_parts.append(page_text)
    return "\n\n".join(text_parts)


def get_pdf_metadata(uploaded_file) -> dict:
    """Return basic metadata: page count + whatever the PDF exposes."""
    reader = PdfReader(uploaded_file)
    return {
        "num_pages": len(reader.pages),
        "metadata": reader.metadata,
    }