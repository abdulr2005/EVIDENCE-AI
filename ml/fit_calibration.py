"""Fit temperature scaling only on an explicitly confirmed held-out dataset.

No calibration artifact is produced by default. Use ``diagnose`` to inspect
the local split audit, and ``fit`` only when a genuinely held-out, claim-level
labeled dataset is available.

The CLI refuses to fit unless ``--confirm-held-out`` is supplied and, when
``--training-data`` is given, the calibration claims have zero claim-ID and
normalized-claim-text overlap with training claims.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ml.calibration import (
    LABEL_ORDER,
    build_calibration_artifact,
    calibration_status,
    fit_temperature_scaling,
    normalize_label,
    resolve_artifact_path,
    write_calibration_artifact,
)


def _normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    return re.sub(r"\s+", " ", text).strip()


def _normalize_claim_text(value: Any) -> str:
    return _normalize_text(value).lower()


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


def _read_rows(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset file not found: {source}")
    suffix = source.suffix.lower()
    if suffix == ".csv":
        with source.open(encoding="utf-8-sig", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        for line_number, line in enumerate(
            source.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {source}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"Line {line_number} of {source} must be a JSON object."
                )
            rows.append(row)
        return rows
    if suffix == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("rows", payload.get("examples", []))
        if not isinstance(payload, list) or any(
            not isinstance(row, dict) for row in payload
        ):
            raise ValueError("JSON dataset must be a list of objects.")
        return payload
    raise ValueError("Unsupported dataset format; use .csv, .jsonl, or .json.")


def _first_present(row: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return None


def load_labeled_examples(path: str | Path) -> list[dict[str, Any]]:
    """Load claim/evidence/label calibration examples from CSV or JSON.

    Accepted field aliases:
    - claim: ``claim``, ``claim_text``, ``hypothesis``
    - evidence: ``evidence``, ``premise``, ``evidence_text``
    - label: ``label``
    - claim id (optional): ``claim_id``, ``id``
    """
    rows = _read_rows(path)
    if not rows:
        raise ValueError("Calibration dataset is empty.")
    examples: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        claim = _normalize_text(
            _first_present(row, ("claim", "claim_text", "hypothesis"))
        )
        evidence = _normalize_text(
            _first_present(row, ("evidence", "premise", "evidence_text"))
        )
        raw_label = _first_present(row, ("label",))
        if not claim:
            raise ValueError(f"Row {index}: claim text is required.")
        if not evidence:
            raise ValueError(f"Row {index}: evidence text is required.")
        if raw_label is None:
            raise ValueError(f"Row {index}: label is required.")
        label = normalize_label(str(raw_label))
        claim_id_value = _first_present(row, ("claim_id", "id"))
        claim_id = (
            str(claim_id_value).strip() if claim_id_value is not None else None
        )
        examples.append(
            {
                "claim_id": claim_id,
                "claim": claim,
                "evidence": evidence,
                "label": label,
            }
        )
    return examples


def load_training_claim_keys(path: str | Path) -> dict[str, Any]:
    """Extract claim ids and normalized claim texts for overlap checking."""
    rows = _read_rows(path)
    claim_ids: set[str] = set()
    claim_texts: set[str] = set()
    for row in rows:
        claim_id_value = _first_present(row, ("claim_id", "id"))
        if claim_id_value is not None:
            claim_ids.add(str(claim_id_value).strip())
        claim_value = _first_present(
            row, ("claim", "claim_text", "hypothesis")
        )
        if claim_value is not None:
            normalized = _normalize_claim_text(claim_value)
            if normalized:
                claim_texts.add(normalized)
    return {
        "rows": len(rows),
        "claim_ids": claim_ids,
        "claim_texts": claim_texts,
    }


def check_claim_overlap(
    examples: Sequence[Mapping[str, Any]],
    training_keys: Mapping[str, Any],
) -> dict[str, Any]:
    """Return claim-ID and normalized-claim-text overlap counts."""
    training_ids = set(training_keys.get("claim_ids") or set())
    training_texts = set(training_keys.get("claim_texts") or set())
    example_ids = {
        str(example["claim_id"]).strip()
        for example in examples
        if example.get("claim_id")
    }
    example_texts = {
        _normalize_claim_text(example.get("claim") or "") for example in examples
    }
    example_texts.discard("")
    id_overlap = sorted(example_ids & training_ids)
    text_overlap = sorted(example_texts & training_texts)
    return {
        "claim_id_overlap": len(id_overlap),
        "claim_text_overlap": len(text_overlap),
        "overlap_claim_ids_sample": id_overlap[:5],
        "overlap_claim_texts_sample": text_overlap[:5],
        "training_rows": int(training_keys.get("rows") or 0),
    }


def _default_scorer(claim: str, evidences: list[str]):
    from ml.deberta_verifier import score_logits

    return score_logits(claim, evidences)


def fit_calibration_from_examples(
    examples: Sequence[Mapping[str, Any]],
    *,
    dataset_path: str | Path | None = None,
    scorer: Callable[[str, list[str]], Any] | None = None,
    training_keys: Mapping[str, Any] | None = None,
    output_path: str | Path | None = None,
    dry_run: bool = False,
    created_utc: str | None = None,
) -> dict[str, Any]:
    """Fit temperature scaling on examples using the local verifier scorer.

    Raises ``ValueError`` if claims overlap ``training_keys`` when supplied.
    Writes an artifact only when ``dry_run`` is false.
    """
    if not examples:
        raise ValueError("At least one calibration example is required.")
    cleaned_examples: list[dict[str, Any]] = []
    for index, example in enumerate(examples, start=1):
        if not isinstance(example, Mapping):
            raise ValueError(f"Example {index} must be a mapping.")
        claim = _normalize_text(example.get("claim"))
        evidence = _normalize_text(example.get("evidence"))
        if not claim or not evidence:
            raise ValueError(f"Example {index} requires claim and evidence text.")
        try:
            label = normalize_label(example.get("label"))
        except ValueError as exc:
            raise ValueError(f"Example {index}: {exc}") from exc
        cleaned_examples.append(
            {
                "claim_id": (
                    str(example.get("claim_id")).strip()
                    if example.get("claim_id") not in (None, "")
                    else None
                ),
                "claim": claim,
                "evidence": evidence,
                "label": label,
            }
        )

    overlap: dict[str, Any] = {
        "claim_id_overlap": 0,
        "claim_text_overlap": 0,
    }
    overlap_checked = False
    if training_keys is not None:
        overlap = check_claim_overlap(cleaned_examples, training_keys)
        overlap_checked = True
        if overlap["claim_id_overlap"] or overlap["claim_text_overlap"]:
            raise ValueError(
                "Refusing to fit calibration: the calibration examples overlap "
                "training claims "
                f"(claim_id_overlap={overlap['claim_id_overlap']}, "
                f"claim_text_overlap={overlap['claim_text_overlap']})."
            )

    score = scorer or _default_scorer
    grouped: dict[str, list[dict[str, Any]]] = {}
    for example in cleaned_examples:
        grouped.setdefault(example["claim"], []).append(example)

    logits_rows: list[list[float]] = []
    labels: list[str] = []
    label_order_seen: list[str] | None = None
    for claim, group in grouped.items():
        result = score(claim, [item["evidence"] for item in group])
        if isinstance(result, tuple) and len(result) == 2:
            logits, label_order = result
        else:
            logits, label_order = result, list(LABEL_ORDER)
        if list(label_order) != list(LABEL_ORDER):
            raise ValueError(
                "Scorer label order does not match the local model mapping: "
                f"{label_order!r}"
            )
        if label_order_seen is None:
            label_order_seen = list(label_order)
        if not isinstance(logits, (list, tuple)) or len(logits) != len(group):
            raise ValueError(
                "Scorer returned a mismatched number of logit rows."
            )
        for row, item in zip(logits, group):
            if not isinstance(row, (list, tuple)) or len(row) != len(LABEL_ORDER):
                raise ValueError("Scorer returned an invalid logits row.")
            logits_rows.append([float(value) for value in row])
            labels.append(item["label"])

    fit_result = fit_temperature_scaling(
        logits_rows, labels, label_order=LABEL_ORDER
    )
    claim_count = len(
        {
            example["claim_id"]
            if example["claim_id"] is not None
            else _normalize_claim_text(example["claim"])
            for example in cleaned_examples
        }
    )
    dataset_label = (
        Path(dataset_path).name if dataset_path is not None else "provided-in-memory"
    )
    dataset_digest = (
        _file_sha256(Path(dataset_path)) if dataset_path is not None else ""
    )
    artifact = build_calibration_artifact(
        fit_result,
        dataset_name=dataset_label,
        dataset_sha256=dataset_digest,
        claim_count=claim_count,
        training_overlap_checked=overlap_checked,
        training_overlap=overlap,
        created_utc=created_utc
        or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    written_path: Path | None = None
    if not dry_run:
        target = resolve_artifact_path(output_path)
        written_path = write_calibration_artifact(artifact, target)
    return {
        "artifact": artifact,
        "fit_result": fit_result,
        "overlap": overlap,
        "training_overlap_checked": overlap_checked,
        "dry_run": bool(dry_run),
        "output_path": str(written_path) if written_path is not None else None,
    }


def _csv_summary(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"present": False}
    rows = _read_rows(path)
    columns = set(rows[0].keys()) if rows else set()
    claim_ids = {
        str(row.get("claim_id") or row.get("\ufeffclaim_id") or "").strip()
        for row in rows
        if (row.get("claim_id") or row.get("\ufeffclaim_id"))
    }
    claim_texts = {
        _normalize_claim_text(
            row.get("claim") or row.get("\ufeffclaim") or row.get("claim_clean")
        )
        for row in rows
    }
    claim_texts.discard("")
    labels = Counter()
    labeled_rows = 0
    if "label" in columns:
        for row in rows:
            value = str(row.get("label") or "").strip()
            if value:
                labeled_rows += 1
                labels[normalize_label(value)] += 1
    return {
        "present": True,
        "rows": len(rows),
        "unique_claim_ids": len(claim_ids),
        "unique_claim_texts": len(claim_texts),
        "has_label_column": "label" in columns,
        "labeled_rows": labeled_rows,
        "label_counts": dict(sorted(labels.items())),
        "claim_ids": claim_ids,
        "claim_texts": claim_texts,
    }


def build_diagnostic_report(project_root: str | Path | None = None) -> dict[str, Any]:
    """Audit local datasets/calibration state without fabricating metrics."""
    root = (
        Path(project_root).resolve()
        if project_root is not None
        else Path(__file__).resolve().parents[1]
    )
    processed_dir = root / "data" / "processed"
    raw_dir = root / "data" / "raw" / "scifact"
    notebook_path = root / "notebooks" / "04_SciFact_DeBERTa_NLI.ipynb"

    splits: dict[str, dict[str, Any]] = {}
    for filename in (
        "train_processed.csv",
        "dev_processed.csv",
        "test_claims_processed.csv",
    ):
        summary = _csv_summary(processed_dir / filename)
        summary.pop("claim_ids", None)
        summary.pop("claim_texts", None)
        splits[filename] = summary

    train_raw = _csv_summary(processed_dir / "train_processed.csv")
    dev_raw = _csv_summary(processed_dir / "dev_processed.csv")
    train_ids = train_raw.pop("claim_ids", set())
    train_texts = train_raw.pop("claim_texts", set())
    dev_ids = dev_raw.pop("claim_ids", set())
    dev_texts = dev_raw.pop("claim_texts", set())

    raw_splits: dict[str, Any] = {}
    for split in ("train", "dev", "test"):
        raw_path = raw_dir / f"claims_{split}.jsonl"
        if not raw_path.is_file():
            raw_splits[split] = {"present": False}
            continue
        rows = _read_rows(raw_path)
        raw_splits[split] = {
            "present": True,
            "claims": len(rows),
            "claims_with_evidence": sum(
                1 for row in rows if isinstance(row, dict) and row.get("evidence")
            ),
            "labelled_evidence_present": any(
                isinstance(row, dict) and bool(row.get("evidence"))
                for row in rows
            ),
        }

    notebook_text = ""
    notebook_present = notebook_path.is_file()
    if notebook_present:
        try:
            notebook_text = notebook_path.read_text(encoding="utf-8")
        except OSError:
            notebook_text = ""
    notebook_combines_dev = (
        "claims_dev.jsonl" in notebook_text
        and "GroupShuffleSplit" in notebook_text
        and "val_f1" in notebook_text
    )

    test_summary = splits["test_claims_processed.csv"]
    labeled_test_available = bool(
        test_summary.get("present") and test_summary.get("labeled_rows", 0) > 0
    )
    dev_overlap_ids = len(train_ids & dev_ids)
    dev_overlap_texts = len(train_texts & dev_texts)

    if labeled_test_available:
        reason = (
            "A labeled test file exists locally, but no manifest-verified untouched "
            "held-out calibration split is recorded; calibration remains disabled "
            "until a confirmed held-out dataset is supplied to fit_calibration."
        )
    elif notebook_combines_dev:
        reason = (
            "The official SciFact test claims are unlabeled. The local training "
            "notebook combines claims_train and claims_dev claims, uses a claim-level "
            "80/20 GroupShuffleSplit, and selects the shipped checkpoint on the 20% "
            "validation split. Every labeled claim is therefore either trained on or "
            "used for model selection, so no untouched held-out claim-level calibration "
            "set exists for the current checkpoint."
        )
    else:
        reason = (
            "No labeled untouched held-out claim-level calibration dataset could be "
            "verified locally; calibration remains disabled."
        )

    status = calibration_status()
    return {
        "calibration": status,
        "processed_datasets": splits,
        "raw_scifact": raw_splits,
        "overlap_audit": {
            "dev_train_claim_id_overlap": dev_overlap_ids,
            "dev_train_claim_text_overlap": dev_overlap_texts,
            "notebook_combines_train_and_dev": notebook_combines_dev,
            "notebook_present": notebook_present,
        },
        "properly_heldout_dataset_available": False,
        "reason": reason,
        "calibration_metrics": None,
        "metrics_note": (
            "No calibration or performance metrics were computed because no "
            "untouched held-out labeled dataset exists for this checkpoint."
        ),
    }


def _print_diagnose_text(report: Mapping[str, Any]) -> None:
    calibration = report.get("calibration") or {}
    print("EVIDENCE-AI DeBERTa calibration diagnostic")
    print(
        "Calibration flag: "
        f"{'enabled' if calibration.get('enabled') else 'disabled'} "
        f"({calibration.get('reason')})"
    )
    print(f"Artifact path: {calibration.get('artifact_path')}")
    for name, summary in (report.get("processed_datasets") or {}).items():
        if summary.get("present"):
            print(
                f"{name}: rows={summary.get('rows')}, "
                f"unique_claim_ids={summary.get('unique_claim_ids')}, "
                f"labeled_rows={summary.get('labeled_rows')}, "
                f"labels={summary.get('label_counts')}"
            )
        else:
            print(f"{name}: not found")
    overlap = report.get("overlap_audit") or {}
    print(
        "Dev/train overlap: "
        f"claim_ids={overlap.get('dev_train_claim_id_overlap')}, "
        f"claim_texts={overlap.get('dev_train_claim_text_overlap')}"
    )
    print(
        "Held-out dataset available: "
        f"{report.get('properly_heldout_dataset_available')}"
    )
    print(f"Conclusion: {report.get('reason')}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit data splits or fit temperature-scaling calibration on an "
            "explicitly confirmed held-out dataset."
        )
    )
    subparsers = parser.add_subparsers(dest="command")
    diagnose_parser = subparsers.add_parser(
        "diagnose", help="Audit data splits and calibration status"
    )
    diagnose_parser.add_argument(
        "--json", action="store_true", help="Print JSON output"
    )
    diagnose_parser.add_argument("--project-root", default=None)

    fit_parser = subparsers.add_parser(
        "fit", help="Fit temperature scaling from held-out labeled examples"
    )
    fit_parser.add_argument("--dataset", required=True)
    fit_parser.add_argument("--output", default=None)
    fit_parser.add_argument("--training-data", default=None)
    fit_parser.add_argument("--dry-run", action="store_true")
    fit_parser.add_argument("--json", action="store_true")
    fit_parser.add_argument(
        "--confirm-held-out",
        action="store_true",
        help="Confirm the dataset is an untouched claim-level held-out split",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        arguments = ["diagnose"]
    parser = build_parser()
    args = parser.parse_args(arguments)
    command = args.command or "diagnose"

    if command == "diagnose":
        report = build_diagnostic_report(getattr(args, "project_root", None))
        if getattr(args, "json", False):
            print(json.dumps(report, indent=2, sort_keys=True, default=str))
        else:
            _print_diagnose_text(report)
        return 0

    if command == "fit":
        if not args.confirm_held_out:
            print(
                "Refusing to fit calibration: --confirm-held-out is required. "
                "Calibration may only be fit on an untouched claim-level held-out "
                "dataset (never on training, dev, or model-selection splits).",
                file=sys.stderr,
            )
            return 2
        try:
            examples = load_labeled_examples(args.dataset)
            training_keys = None
            if args.training_data:
                training_keys = load_training_claim_keys(args.training_data)
            result = fit_calibration_from_examples(
                examples,
                dataset_path=args.dataset,
                training_keys=training_keys,
                output_path=args.output,
                dry_run=bool(args.dry_run),
            )
        except (OSError, ValueError) as exc:
            print(f"Calibration fit refused/failed: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:  # pragma: no cover - defensive CLI boundary
            print(f"Calibration fit failed: {exc}", file=sys.stderr)
            return 1
        summary = {
            "temperature": result["artifact"]["temperature"],
            "fit": result["artifact"]["fit"],
            "dry_run": result["dry_run"],
            "output_path": result["output_path"],
        }
        if getattr(args, "json", False):
            print(json.dumps(summary, indent=2, sort_keys=True, default=str))
        else:
            print(f"Fitted temperature: {summary['temperature']:.6f}")
            print(f"Dry run: {summary['dry_run']}")
            if summary["output_path"]:
                print(f"Calibration artifact written: {summary['output_path']}")
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
