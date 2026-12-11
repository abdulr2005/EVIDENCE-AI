from pathlib import Path
import pymupdf


def extract_pdf(file_path: str | Path) -> dict:
    """
    Extract text from a research paper PDF.

    Returns:
        A dictionary containing the file name,
        page count, extracted pages, and full text.
    """

    pdf_path = Path(file_path)

    # 1. Validate the file
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("The uploaded file must be a PDF.")

    # 2. Open the PDF
    with pymupdf.open(pdf_path) as document:

        pages = []

        # 3. Extract text page by page
        for page_number, page in enumerate(document, start=1):

            page_text = page.get_text("text").strip()

            pages.append({
                "page_number": page_number,
                "text": page_text
            })

        # 4. Combine all extracted text
        full_text = "\n\n".join(
            page["text"]
            for page in pages
            if page["text"]
        )

        # 5. Detect scanned PDFs
        if not full_text.strip():
            raise ValueError(
                "No readable text found. "
                "This PDF may contain scanned images."
            )

        # 6. Return extracted document
        return {
            "file_name": pdf_path.name,
            "page_count": len(document),
            "pages": pages,
            "full_text": full_text
        }