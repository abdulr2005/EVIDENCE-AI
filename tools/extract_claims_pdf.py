"""Optional real-API integration run: python tools/extract_claims_pdf.py paper.pdf"""

import argparse
from pathlib import Path

from app.services.claim_extraction import extract_document_claims
from ingestion.claim_extractor import claims_to_json
from ingestion.pdf_loader import extract_pdf


def write_result_json(result: dict, output: Path) -> None:
    """Write the same reconciled export schema used by the Review page."""
    output.write_text(claims_to_json(result), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Extract claims from a local PDF using configured OpenRouter access.")
    parser.add_argument("pdf", type=Path, help="Path to a text-readable research PDF")
    parser.add_argument("--output", type=Path, help="JSON output path (defaults to <pdf>_claims.json)")
    args = parser.parse_args()
    document = extract_pdf(args.pdf)

    def progress(done, total, page):
        print(f"Processed {done}/{total} selected pages (page {page})")

    result = extract_document_claims(document, progress_callback=progress)
    output = args.output or args.pdf.with_name(f"{args.pdf.stem}_claims.json")
    write_result_json(result, output)
    print(
        f"Claims: {result['total_claims']} source-matched: {result['source_matched_claims']} "
        f"source-match errors: {result['source_match_errors']} failed pages: {len(result['failed_pages'])}"
    )
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
