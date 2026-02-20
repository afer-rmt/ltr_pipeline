#!/usr/bin/env python3
"""Build Phase 1 CV input JSONL from processed CV JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def extract_document_id(payload: dict) -> str:
    """Extract canonical document ID from processed payload."""
    return (
        payload.get("metadata", {}).get("document_id")
        or payload.get("vespa_index_summary", {}).get("document_id")
        or payload.get("vespa_document", {}).get("id")
        or ""
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert processed CV directory to Phase 1 CV JSONL input."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    args = parser.parse_args()

    files = sorted(args.input_dir.glob("*.json"))
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    with args.output_jsonl.open("w", encoding="utf-8") as out_f:
        for file_path in files:
            try:
                data = json.loads(file_path.read_text(encoding="utf-8"))
            except Exception:
                skipped += 1
                continue

            extracted = data.get("extracted", {})
            vespa_doc = data.get("vespa_document", {})
            doc_id = extract_document_id(data)

            candidate_name = (
                extracted.get("candidateName")
                or vespa_doc.get("candidateName")
                or f"Unknown-{doc_id[:8]}"
                if doc_id
                else "Unknown"
            )

            record = {
                "document_id": doc_id,
                "candidateName": candidate_name,
                "headline": extracted.get("headline") or vespa_doc.get("headline") or "",
                "location": extracted.get("location") or {},
                "skills": extracted.get("skills") or {},
                "education": extracted.get("education") or [],
                "experience": extracted.get("experience") or [],
                "certifications": extracted.get("certifications") or [],
                "description": extracted.get("description") or {},
                "roleClassification": extracted.get("roleClassification") or {},
            }
            out_f.write(json.dumps(record, ensure_ascii=True) + "\n")
            written += 1

    print(
        json.dumps(
            {
                "input_files": len(files),
                "written": written,
                "skipped": skipped,
                "output": str(args.output_jsonl),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
