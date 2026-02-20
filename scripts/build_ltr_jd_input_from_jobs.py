#!/usr/bin/env python3
"""Build Phase 1 JD input JSONL from flat jobs JSONL."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


def make_assistant_html(job: dict) -> str:
    """Create minimal HTML block compatible with JD parser."""
    title = html.escape(str(job.get("title", "Untitled Job")))
    description = html.escape(str(job.get("description", "")))
    location = html.escape(str(job.get("location", "")))
    contract = html.escape(str(job.get("contract_type", "FULL_TIME")))
    industry = html.escape(str(job.get("company_name", "")))

    responsibilities = [
        html.escape(str(x))
        for x in (job.get("must_have_skills") or [])[:10]
        if str(x).strip()
    ]
    skills = [
        html.escape(str(x))
        for x in (job.get("skills") or [])[:20]
        if str(x).strip()
    ]

    resp_items = "".join(f"<li>{x}</li>" for x in responsibilities)
    skill_items = "".join(f"<li>{x}</li>" for x in skills)

    return (
        f"<h1>{title}</h1>"
        f"<p>Location: {location}</p>"
        f"<p>Contract Type: {contract}</p>"
        f"<p>Industry: {industry}</p>"
        f"<h2>Responsibilities</h2><ul>{resp_items}</ul>"
        f"<h2>Skills and Experience</h2><ul>{skill_items}</ul>"
        f"<p>{description}</p>"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert jobs.jsonl to Phase 1 JD JSONL input."
    )
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    args = parser.parse_args()

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.input_jsonl.open("r", encoding="utf-8") as in_f, args.output_jsonl.open(
        "w", encoding="utf-8"
    ) as out_f:
        for line in in_f:
            line = line.strip()
            if not line:
                continue
            try:
                job = json.loads(line)
            except Exception:
                continue

            title = str(job.get("title", "Untitled Job"))
            location = str(job.get("location", ""))
            contract = str(job.get("contract_type", "FULL_TIME"))
            user_prompt = (
                f"job description for a {title}, "
                f"that will work in {location or 'Remote'}. "
                f"This will be a {contract} contract position."
            )
            assistant_content = make_assistant_html(job)

            record = {
                "messages": [
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": assistant_content},
                ]
            }
            out_f.write(json.dumps(record, ensure_ascii=True) + "\n")
            written += 1

    print(json.dumps({"written": written, "output": str(args.output_jsonl)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
