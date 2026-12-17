"""UI-facing service wrappers for PDF processing backend functions."""

import tempfile
from pathlib import Path
from typing import Optional
import streamlit as st

from ingestion.pdf_loader import extract_pdf


def extract_uploaded_pdf(uploaded_file) -> dict:
    """
    Extract text from an uploaded PDF file.
    
    Args:
        uploaded_file: Streamlit uploaded file object
        
    Returns:
        Dictionary with file_name, page_count, pages, and full_text
    """
    if uploaded_file is None:
        raise ValueError("No file uploaded")

    # Save uploaded file to temporary location
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getbuffer())
        tmp_path = tmp_file.name

    try:
        result = extract_pdf(tmp_path)
        # The extractor reports the temporary filename; preserve the user's file name.
        result["file_name"] = getattr(uploaded_file, "name", result.get("file_name"))
        return result
    finally:
        # Clean up temp file
        try:
            Path(tmp_path).unlink()
        except Exception:
            pass


def format_page_count(count: int) -> str:
    """Format page count for display."""
    return f"{count} page{'s' if count != 1 else ''}"


def format_file_size(size_bytes: int) -> str:
    """Format file size for display."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"