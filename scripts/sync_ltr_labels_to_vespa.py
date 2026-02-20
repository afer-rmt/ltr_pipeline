#!/usr/bin/env python3
"""Sync LTR labels into Vespa candidate documents.

Supported input formats:
1) Pointwise labels file (e.g. labels_admission_officer.json):
   {
     "results": [{"candidate_id": "...", "label": 2}, ...]
   }

2) Phase 3 grades file (e.g. grades.json):
   {
     "job_id_1": {"candidate_id_1": 3, "candidate_id_2": 1},
     "job_id_2": {"candidate_id_1": 2}
   }

This script updates only the `label` field in Vespa using partial updates:
{"fields": {"label": {"assign": <int>}}}
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

import httpx

try:
    from config.settings import get_settings
except ModuleNotFoundError:
    get_settings = None


def _safe_int(value: Any) -> int | None:
    """Convert numeric-like value to int if possible."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit() or (
            stripped.startswith("-") and stripped[1:].isdigit()
        ):
            return int(stripped)
    return None


def _load_labels_from_pointwise(data: dict[str, Any]) -> dict[str, list[int]]:
    """Load labels from {'results': [{'candidate_id', 'label'}]} format."""
    labels: dict[str, list[int]] = {}
    results = data.get("results", [])
    if not isinstance(results, list):
        return labels

    for item in results:
        if not isinstance(item, dict):
            continue
        candidate_id = item.get("candidate_id")
        label = _safe_int(item.get("label"))
        if not candidate_id or label is None:
            continue
        labels.setdefault(candidate_id, []).append(label)

    return labels


def _load_labels_from_grades(
    data: dict[str, Any], job_id: str | None = None
) -> dict[str, list[int]]:
    """Load labels from {'job_id': {'candidate_id': grade}} format."""
    labels: dict[str, list[int]] = {}

    if job_id is not None:
        if job_id not in data:
            raise ValueError(f"job_id '{job_id}' not found in grades file")
        job_items = [(job_id, data[job_id])]
    else:
        job_items = data.items()

    for _, candidate_map in job_items:
        if not isinstance(candidate_map, dict):
            continue
        for candidate_id, grade in candidate_map.items():
            label = _safe_int(grade)
            if not candidate_id or label is None:
                continue
            labels.setdefault(candidate_id, []).append(label)

    return labels


def load_labels(path: Path, job_id: str | None = None) -> dict[str, list[int]]:
    """Load candidate labels from a JSON file."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected JSON object at root")

    # Format 1: pointwise labels
    if "results" in data:
        return _load_labels_from_pointwise(data)

    # Format 2: phase3 grades by job_id
    return _load_labels_from_grades(data, job_id=job_id)


def aggregate_labels(
    labels_by_candidate: dict[str, list[int]],
    strategy: str,
) -> dict[str, int]:
    """Aggregate multiple labels per candidate into one label."""
    aggregated: dict[str, int] = {}
    for candidate_id, values in labels_by_candidate.items():
        if not values:
            continue
        if strategy == "max":
            aggregated[candidate_id] = max(values)
        elif strategy == "min":
            aggregated[candidate_id] = min(values)
        elif strategy == "mean":
            aggregated[candidate_id] = int(round(sum(values) / len(values)))
        else:  # "last"
            aggregated[candidate_id] = values[-1]
    return aggregated


def merge_label_sources(
    sources: list[dict[str, list[int]]],
) -> dict[str, list[int]]:
    """Merge per-candidate label lists from multiple files."""
    merged: dict[str, list[int]] = {}
    for source in sources:
        for candidate_id, values in source.items():
            merged.setdefault(candidate_id, []).extend(values)
    return merged


async def update_candidate_label(
    client: httpx.AsyncClient,
    vespa_url: str,
    namespace: str,
    candidate_id: str,
    label: int,
) -> tuple[bool, str]:
    """Patch one candidate label in Vespa."""
    url = f"{vespa_url.rstrip('/')}/document/v1/{namespace}/candidate/docid/{candidate_id}"
    payload = {"fields": {"label": {"assign": label}}}
    try:
        response = await client.put(
            url,
            json=payload,
            params={"create": "false"},
        )
    except Exception as exc:  # pragma: no cover - network/runtime errors
        return False, f"{candidate_id}: request failed ({exc})"

    if response.status_code in (200, 202):
        return True, f"{candidate_id}: updated to {label}"

    return (
        False,
        f"{candidate_id}: {response.status_code} {response.text[:300]}",
    )


async def run_sync(
    candidate_labels: dict[str, int],
    vespa_url: str,
    namespace: str,
    concurrency: int,
    dry_run: bool,
) -> dict[str, Any]:
    """Run concurrent updates to Vespa."""
    if dry_run:
        for candidate_id, label in candidate_labels.items():
            print(f"[DRY-RUN] would update {candidate_id} -> label={label}")
        return {"success": len(candidate_labels), "failed": 0, "errors": []}

    timeout = httpx.Timeout(30.0)
    errors: list[str] = []
    success = 0

    semaphore = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=timeout) as client:
        health = await client.get(f"{vespa_url.rstrip('/')}/state/v1/health")
        if health.status_code != 200:
            raise RuntimeError(
                f"Vespa health check failed ({health.status_code}): {health.text[:200]}"
            )

        async def _one(candidate_id: str, label: int) -> None:
            nonlocal success
            async with semaphore:
                ok, message = await update_candidate_label(
                    client=client,
                    vespa_url=vespa_url,
                    namespace=namespace,
                    candidate_id=candidate_id,
                    label=label,
                )
                if ok:
                    success += 1
                else:
                    errors.append(message)

        tasks = [
            _one(candidate_id, label)
            for candidate_id, label in candidate_labels.items()
        ]
        await asyncio.gather(*tasks)

    return {"success": success, "failed": len(errors), "errors": errors}


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    if get_settings is not None:
        settings = get_settings()
        vespa_url_default = settings.VESPA_URL
        namespace_default = settings.VESPA_NAMESPACE
    else:
        vespa_url_default = os.getenv("VESPA_URL", "http://localhost:8080")
        namespace_default = os.getenv("VESPA_NAMESPACE", "cvparser")

    parser = argparse.ArgumentParser(
        description="Sync LTR-generated candidate labels into Vespa."
    )
    parser.add_argument(
        "--labels-file",
        type=Path,
        action="append",
        required=True,
        help="Path to labels JSON file. Repeat for multiple files.",
    )
    parser.add_argument(
        "--job-id",
        help=(
            "When labels file is Phase 3 grades.json, sync only this job_id. "
            "If omitted, all jobs are included."
        ),
    )
    parser.add_argument(
        "--aggregate",
        choices=["last", "max", "min", "mean"],
        default="last",
        help=(
            "How to combine multiple labels per candidate (across files/jobs). "
            "Default: last"
        ),
    )
    parser.add_argument(
        "--vespa-url",
        default=vespa_url_default,
        help=f"Vespa base URL (default: {vespa_url_default})",
    )
    parser.add_argument(
        "--namespace",
        default=namespace_default,
        help=f"Vespa namespace (default: {namespace_default})",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=20,
        help="Concurrent Vespa updates (default: 20)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print intended updates without writing to Vespa",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Exit if any labels file cannot be parsed",
    )
    return parser


def main() -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()

    sources: list[dict[str, list[int]]] = []
    for labels_file in args.labels_file:
        try:
            loaded = load_labels(labels_file, job_id=args.job_id)
            print(
                f"Loaded {len(loaded)} candidates from {labels_file}"
            )
            sources.append(loaded)
        except Exception as exc:
            message = f"Failed to load {labels_file}: {exc}"
            if args.fail_fast:
                raise RuntimeError(message) from exc
            print(f"[WARN] {message}")

    if not sources:
        print("No valid labels loaded. Nothing to do.")
        return 1

    merged = merge_label_sources(sources)
    candidate_labels = aggregate_labels(merged, strategy=args.aggregate)
    print(f"Prepared {len(candidate_labels)} candidate label updates")

    result = asyncio.run(
        run_sync(
            candidate_labels=candidate_labels,
            vespa_url=args.vespa_url,
            namespace=args.namespace,
            concurrency=max(1, args.concurrency),
            dry_run=args.dry_run,
        )
    )

    print(
        f"Done. Success={result['success']} Failed={result['failed']}"
    )
    if result["errors"]:
        print("Sample errors:")
        for err in result["errors"][:20]:
            print(f"  - {err}")
        if len(result["errors"]) > 20:
            print(f"  ... and {len(result['errors']) - 20} more")

    return 0 if result["failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
