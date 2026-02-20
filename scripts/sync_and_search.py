#!/usr/bin/env python3
"""Sync/search workflow for one or all jobs.

Flow:
1. Load grades JSON/JSONL
2. For each selected job:
   a. Update candidate labels in Vespa for that job
   b. Call search-candidates API for that job
   c. Save response to job_{i}.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# Load environment
VESPA_URL = os.getenv("VESPA_URL", "http://ai-smooth.rmt-labs.local")
VESPA_NAMESPACE = os.getenv("VESPA_NAMESPACE", "cvparser")
API_BASE_URL = os.getenv("API_BASE_URL", "http://api-smooth.rmt-labs.local")
TOKEN_URL = os.getenv("TOKEN_URL", "https://iam-smooth.rmt-labs.dev/realms/dev/protocol/openid-connect/token")
CLIENT_ID = os.getenv("CLIENT_ID", "ai-backend")
CLIENT_SECRET = os.getenv("CLIENT_SECRET", "")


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
        if stripped.isdigit() or (stripped.startswith("-") and stripped[1:].isdigit()):
            return int(stripped)
    return None


def load_job_labels(path: Path, job_id: str) -> dict[str, int]:
    """Load candidate->label mapping for one job from JSON or JSONL."""
    if path.suffix.lower() == ".jsonl":
        labels: dict[str, int] = {}
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    continue

                # Format: {"job_id": "...", "candidate_id": "...", "label": 2}
                if row.get("job_id") == job_id and "candidate_id" in row:
                    label = _safe_int(row.get("label"))
                    if label is not None:
                        labels[str(row["candidate_id"])] = label
                    continue

                # Format: {"job_id": "...", "grades": {"cid": 2, ...}}
                if row.get("job_id") == job_id and isinstance(row.get("grades"), dict):
                    for candidate_id, label_raw in row["grades"].items():
                        label = _safe_int(label_raw)
                        if label is not None:
                            labels[str(candidate_id)] = label
                    continue

                # Format: {"job_id": "...", "candidates": {"cid": 2, ...}}
                if row.get("job_id") == job_id and isinstance(row.get("candidates"), dict):
                    for candidate_id, label_raw in row["candidates"].items():
                        label = _safe_int(label_raw)
                        if label is not None:
                            labels[str(candidate_id)] = label
                    continue

                # Format: {"<job_id>": {"cid": 2, ...}}
                if job_id in row and isinstance(row[job_id], dict):
                    for candidate_id, label_raw in row[job_id].items():
                        label = _safe_int(label_raw)
                        if label is not None:
                            labels[str(candidate_id)] = label
                    continue

                # Format: {"candidate_id": "...", "label": 2} (job implied)
                if "candidate_id" in row and "label" in row and "job_id" not in row:
                    label = _safe_int(row.get("label"))
                    if label is not None:
                        labels[str(row["candidate_id"])] = label
                    continue

                if line_no == 1 and not labels:
                    # Keep message short to avoid noisy output while still being helpful
                    print(f"[WARN] Unrecognized JSONL schema in {path}")

        if not labels:
            raise ValueError(f"No labels found for job_id '{job_id}' in {path}")
        return labels

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected JSON object at root")
    if job_id not in data:
        raise ValueError(f"job_id '{job_id}' not found in {path}")
    candidate_map = data[job_id]
    if not isinstance(candidate_map, dict):
        raise ValueError(f"{path}: expected '{job_id}' value to be an object")

    labels = {}
    for candidate_id, label_raw in candidate_map.items():
        label = _safe_int(label_raw)
        if label is not None:
            labels[str(candidate_id)] = label
    if not labels:
        raise ValueError(f"No valid candidate labels for job_id '{job_id}' in {path}")
    return labels


def load_all_job_labels(path: Path) -> dict[str, dict[str, int]]:
    """Load job_id -> {candidate_id -> label} from JSON or JSONL."""
    jobs: dict[str, dict[str, int]] = {}

    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    continue

                # {"job_id":"...", "candidate_id":"...", "label":2}
                if "job_id" in row and "candidate_id" in row and "label" in row:
                    job_id = str(row["job_id"])
                    label = _safe_int(row["label"])
                    if label is not None:
                        jobs.setdefault(job_id, {})[str(row["candidate_id"])] = label
                    continue

                # {"job_id":"...", "grades":{"cid":2}}
                if "job_id" in row and isinstance(row.get("grades"), dict):
                    job_id = str(row["job_id"])
                    target = jobs.setdefault(job_id, {})
                    for candidate_id, label_raw in row["grades"].items():
                        label = _safe_int(label_raw)
                        if label is not None:
                            target[str(candidate_id)] = label
                    continue

                # {"job_id":"...", "candidates":{"cid":2}}
                if "job_id" in row and isinstance(row.get("candidates"), dict):
                    job_id = str(row["job_id"])
                    target = jobs.setdefault(job_id, {})
                    for candidate_id, label_raw in row["candidates"].items():
                        label = _safe_int(label_raw)
                        if label is not None:
                            target[str(candidate_id)] = label
                    continue

                # {"<job_id>":{"cid":2}}
                for key, value in row.items():
                    if isinstance(value, dict):
                        target = jobs.setdefault(str(key), {})
                        for candidate_id, label_raw in value.items():
                            label = _safe_int(label_raw)
                            if label is not None:
                                target[str(candidate_id)] = label

        jobs = {job_id: labels for job_id, labels in jobs.items() if labels}
        if not jobs:
            raise ValueError(f"No valid job labels found in {path}")
        return jobs

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected JSON object at root")

    for job_id, candidate_map in data.items():
        if not isinstance(candidate_map, dict):
            continue
        labels: dict[str, int] = {}
        for candidate_id, label_raw in candidate_map.items():
            label = _safe_int(label_raw)
            if label is not None:
                labels[str(candidate_id)] = label
        if labels:
            jobs[str(job_id)] = labels

    if not jobs:
        raise ValueError(f"No valid job labels found in {path}")
    return jobs


def get_access_token() -> str:
    """Get OAuth2 access token."""
    response = httpx.post(
        TOKEN_URL,
        data={
            "grant_type": "client_credentials",
            "client_id": CLIENT_ID,
            "client_secret": CLIENT_SECRET,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()["access_token"]


async def update_candidate_label(
    client: httpx.AsyncClient,
    candidate_id: str,
    label: int,
) -> tuple[bool, str]:
    """Update a single candidate's label in Vespa."""
    url = f"{VESPA_URL.rstrip('/')}/document/v1/{VESPA_NAMESPACE}/candidate/docid/{candidate_id}"
    payload = {"fields": {"label": {"assign": label}}}
    
    try:
        response = await client.put(
            url,
            json=payload,
            params={"create": "false"},
        )
        if response.status_code in (200, 202):
            return True, "OK"
        return False, f"HTTP {response.status_code}"
    except Exception as e:
        return False, str(e)


async def sync_labels_for_job(
    candidate_labels: dict[str, int],
    dry_run: bool = False,
) -> dict[str, Any]:
    """Sync candidate labels for a single job."""
    if dry_run:
        for cid, label in candidate_labels.items():
            print(f"    [DRY-RUN] {cid} -> label={label}")
        return {"success": len(candidate_labels), "failed": 0, "errors": [], "dry_run": True}
    
    timeout = httpx.Timeout(30.0)
    results = {"success": 0, "failed": 0, "errors": []}
    
    async with httpx.AsyncClient(timeout=timeout) as client:
        for candidate_id, label in candidate_labels.items():
            ok, msg = await update_candidate_label(client, candidate_id, label)
            if ok:
                results["success"] += 1
            else:
                results["failed"] += 1
                results["errors"].append(f"{candidate_id}: {msg}")
    
    return results


def search_candidates_for_job(
    token: str,
    job_id: str,
    limit: int = 200,
) -> dict | None:
    """Call search-candidates API for a job."""
    url = f"{API_BASE_URL}/api/v1/jobs/{job_id}/search-candidates"
    headers = {
        "Authorization": f"Bearer {token}",
        "accept": "application/json",
        "Content-Type": "application/json",
    }
    payload = {
        "limit": limit,
        "userProfileIds": [ ],
    }
    
    try:
        response = httpx.post(
            url,
            json=payload,
            headers=headers,
            timeout=60.0,
        )
        if response.status_code == 200:
            return response.json()
        print(f"  ERROR: HTTP {response.status_code} - {response.text[:200]}")
        return None
    except Exception as e:
        print(f"  ERROR: {e}")
        return None


def main():
    """Run sync->search workflow for one or all jobs."""
    parser = argparse.ArgumentParser(
        description="For each selected job: sync labels -> search candidates"
    )
    parser.add_argument(
        "--grades", type=Path, required=True,
        help="Path to grades file (.json or .jsonl)"
    )
    parser.add_argument(
        "--job-id",
        help="Optional: process only one job ID; otherwise process all jobs in grades"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/search_results"),
        help="Output directory for search results"
    )
    parser.add_argument(
        "--limit", type=int, default=200,
        help="Max candidates per search"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print updates without executing"
    )
    parser.add_argument(
        "--skip-sync", action="store_true",
        help="Skip label sync, only search"
    )
    args = parser.parse_args()
    
    # Load labels
    print(f"\n{'='*60}")
    print("LOADING GRADES")
    print(f"{'='*60}")
    if args.job_id:
        selected_jobs = {args.job_id: load_job_labels(args.grades, args.job_id)}
        print(f"Loaded job: {args.job_id}")
    else:
        selected_jobs = load_all_job_labels(args.grades)
        print(f"Loaded all jobs from grades file")
    total_jobs = len(selected_jobs)
    total_labels = sum(len(labels) for labels in selected_jobs.values())
    print(f"Jobs: {total_jobs}")
    print(f"Total candidate labels: {total_labels}")
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get token
    print(f"\n{'='*60}")
    print("AUTHENTICATING")
    print(f"{'='*60}")
    
    token = get_access_token()
    print("Got access token")
    
    # Process selected jobs
    print(f"\n{'='*60}")
    print("PROCESSING JOBS (Sync Labels -> Search)")
    print(f"{'='*60}")
    results: dict[str, dict[str, Any]] = {}
    for i, (job_id, candidate_labels) in enumerate(selected_jobs.items(), 1):
        print(f"\n{'─'*60}")
        print(f"[{i}/{total_jobs}] Job: {job_id}")
        print(f"{'─'*60}")

        result: dict[str, Any] = {
            "job_id": job_id,
            "candidates": list(candidate_labels.keys()),
            "labels": candidate_labels,
        }

        # Step 1: Sync labels
        if not args.skip_sync:
            print(f"  Step 1: Syncing {len(candidate_labels)} candidate labels...")
            sync_result = asyncio.run(
                sync_labels_for_job(candidate_labels, dry_run=args.dry_run)
            )
            result["sync"] = sync_result
            print(f"    Success: {sync_result['success']}, Failed: {sync_result['failed']}")
            if sync_result.get("errors"):
                for err in sync_result["errors"][:3]:
                    print(f"      - {err}")
        else:
            print("  Step 1: [Skipped]")
            result["sync"] = {"skipped": True}

        # Step 2: Search candidates
        print("  Step 2: Searching candidates...")
        if args.dry_run:
            print(
                f"    [DRY-RUN] Would call: "
                f"POST {API_BASE_URL}/api/v1/jobs/{job_id}/search-candidates"
            )
            result["search"] = {"dry_run": True}
        else:
            search_result = search_candidates_for_job(token, job_id, limit=args.limit)
            if search_result:
                output_file = args.output_dir / f"job_{i}.json"
                with output_file.open("w", encoding="utf-8") as f:
                    json.dump(search_result, f, indent=2)

                candidates_count = len(
                    search_result.get("candidates", search_result.get("data", []))
                )
                print(f"    Found {candidates_count} candidates")
                print(f"    Saved to: {output_file.name}")
                result["search"] = {
                    "success": True,
                    "candidates_count": candidates_count,
                    "output_file": str(output_file),
                }
            else:
                result["search"] = {"success": False, "error": "Search failed"}

        # Step 3: Save per-job metadata as job_{i}_meta.json
        meta_file = args.output_dir / f"job_{i}_meta.json"
        with meta_file.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        result["meta_file"] = str(meta_file)
        results[job_id] = result
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    
    sync_success = sum(r.get("sync", {}).get("success", 0) for r in results.values())
    sync_failed = sum(r.get("sync", {}).get("failed", 0) for r in results.values())
    search_success = sum(1 for r in results.values() if r.get("search", {}).get("success"))
    
    summary = {
        "timestamp": datetime.now().isoformat(),
        "grades_file": str(args.grades),
        "job_id": args.job_id,
        "total_jobs": total_jobs,
        "total_labels": total_labels,
        "sync": {"success": sync_success, "failed": sync_failed},
        "search": {"successful": search_success, "total": total_jobs},
        "jobs": results,
    }
    
    summary_file = args.output_dir / "summary.json"
    with summary_file.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    
    print(f"Jobs: {total_jobs}")
    print(f"Labels synced: {sync_success} success, {sync_failed} failed")
    print(f"Searches: {search_success}/{total_jobs} successful")
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
