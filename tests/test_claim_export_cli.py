import csv
import io
import json

from ingestion.claim_extractor import claims_to_csv
from tools.extract_claims_pdf import write_result_json


def test_cli_json_writer_exports_reconciled_counts_and_matches_csv_rows(tmp_path):
    claims = [
        {
            "claim_id": f"P{(index // 10) + 1:03d}_C{(index % 10) + 1:03d}",
            "claim_text": f"Accepted finding number {index + 1} was observed.",
            "source_excerpt": f"Accepted finding number {index + 1} was observed.",
            "source_page": (index // 10) + 1,
            "claim_role": "main_finding",
            "attribution": "authors",
            "source_match_status": "verified",
        }
        for index in range(21)
    ]
    rejected = [
        {
            "claim_id": f"P002_C{index + 8:03d}",
            "claim_text": f"Rejected candidate {index + 1} was incomplete.",
            "source_excerpt": f"Rejected candidate {index + 1} was incomplete.",
            "page_number": 2,
            "source_match_status": "matched",
            "reason": "Incomplete claim.",
        }
        for index in range(5)
    ]
    result = {"claims": claims, "rejected_candidates": rejected}
    json_path = tmp_path / "test_review_2pages_claims.json"

    write_result_json(result, json_path)

    exported = json.loads(json_path.read_text(encoding="utf-8"))
    rows = list(csv.DictReader(io.StringIO(claims_to_csv(result))))
    assert exported["total_candidates"] == 26
    assert exported["accepted_claims"] == 21 == len(exported["claims"]) == len(rows)
    assert exported["rejected_candidates_count"] == 5 == len(exported["rejected_candidates"])
    assert exported["source_matched_claims"] == 21
    assert "does not mean the claim is scientifically verified" in exported["source_matched_claims_definition"]
    assert rows[0]["claim_id"] == exported["claims"][0]["claim_id"]
    assert rows[-1]["source_page"] == str(exported["claims"][-1]["source_page"])
