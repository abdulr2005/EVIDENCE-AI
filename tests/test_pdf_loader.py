import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.pdf_loader import extract_pdf


def main():
    if len(sys.argv) != 2:
        print("Usage: python test_pdf_loader.py <pdf_path>")
        raise SystemExit(1)

    result = extract_pdf(sys.argv[1])

    print("File:", result["file_name"])
    print("Pages:", result["page_count"])
    print("Extracted characters:", len(result["full_text"]))

    print("\nFirst 500 characters:")
    print(result["full_text"][:500])

    print("\nPDF extraction completed successfully!")


if __name__ == "__main__":
    main()
