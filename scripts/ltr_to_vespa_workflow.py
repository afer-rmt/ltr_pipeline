#!/usr/bin/env python3
"""
LTR to Vespa Workflow Script

This script handles the complete workflow:
1. Create/register job descriptions in Vespa and get UUIDs
2. Map LTR short IDs (jd-*) to Vespa UUIDs
3. Sync candidate labels to Vespa per job
4. Call search-candidates API and save responses

Usage:
    # Step 1: Create ID mapping (manual or via API)
    python scripts/ltr_to_vespa_workflow.py map-ids \
        --jd-normalized data/ltr_output/phase1_output/jd_normalized.jsonl \
        --vespa-jobs data/raw/jobs.json \
        --output data/ltr_output/jd_id_mapping.json

    # Step 2: Sync labels to Vespa
    python scripts/ltr_to_vespa_workflow.py sync-labels \
        --grades data/ltr_output/phase3_output/grades.json \
        --id-mapping data/ltr_output/jd_id_mapping.json

    # Step 3: Search candidates per job
    python scripts/ltr_to_vespa_workflow.py search-candidates \
        --id-mapping data/ltr_output/jd_id_mapping.json \
        --output-dir data/ltr_output/search_results
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

load_dotenv()


# =============================================================================
# Configuration
# =============================================================================

CLIENT_ID = os.getenv("CLIENT_ID", "ai-backend")
CLIENT_SECRET = os.getenv("CLIENT_SECRET", "")
TOKEN_URL = os.getenv("TOKEN_URL", "https://iam-smooth.rmt-labs.dev/realms/dev/protocol/openid-connect/token")
API_BASE_URL = os.getenv("API_BASE_URL", "http://api-smooth.rmt-labs.local")
VESPA_URL = os.getenv("VESPA_URL", "http://ai-smooth.rmt-labs.local")
VESPA_NAMESPACE = os.getenv("VESPA_NAMESPACE", "cvparser")


# =============================================================================
# Authentication
# =============================================================================

def get_access_token() -> str:
    """Get OAuth2 access token."""
    response = httpx.post(
        TOKEN_URL,
        data={
            "grant_type": "client_credentials",
            "client_id": CLIENT_ID,
            "client_secret": CLIENT_SECRET,
        },
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()["access_token"]


# =============================================================================
# ID Mapping Commands
# =============================================================================

def create_manual_id_mapping(
    jd_normalized_path: Path,
    vespa_jobs_path: Path | None,
    output_path: Path,
) -> dict[str, dict]:
    """
    Create a manual ID mapping file.
    
    If vespa_jobs_path is provided, attempts fuzzy matching by title.
    Otherwise, creates a template for manual filling.
    """
    # Load JD normalized data
    jds = []
    with jd_normalized_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                jds.append(json.loads(line))
    
    print(f"Loaded {len(jds)} job descriptions from {jd_normalized_path}")
    
    # Load Vespa jobs if provided
    vespa_jobs = {}
    if vespa_jobs_path and vespa_jobs_path.exists():
        with vespa_jobs_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
            for job in data.get("jobs", []):
                title_lower = job.get("title", "").lower()
                vespa_jobs[title_lower] = job
        print(f"Loaded {len(vespa_jobs)} Vespa jobs for matching")
    
    # Create mapping
    mapping = {}
    matched = 0
    unmatched = []
    
    for jd in jds:
        short_id = jd.get("id", "")
        title = jd.get("title", "")
        title_lower = title.lower()
        
        entry = {
            "short_id": short_id,
            "title": title,
            "vespa_uuid": None,
            "experience_level": jd.get("experience_level"),
            "company": jd.get("company_name") or jd.get("company_industry"),
        }
        
        # Try to match by title
        if title_lower in vespa_jobs:
            entry["vespa_uuid"] = vespa_jobs[title_lower]["id"]
            entry["matched_title"] = vespa_jobs[title_lower]["title"]
            matched += 1
        else:
            unmatched.append(title)
        
        mapping[short_id] = entry
    
    print(f"Matched {matched}/{len(jds)} jobs by title")
    if unmatched:
        print(f"Unmatched jobs: {unmatched[:5]}{'...' if len(unmatched) > 5 else ''}")
    
    # Save mapping
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)
    
    print(f"Saved mapping to {output_path}")
    print("\nPlease fill in vespa_uuid for unmatched jobs manually.")
    
    return mapping


def create_job_in_vespa(jd: dict, token: str) -> str | None:
    """
    Create a job in Vespa via the API and return its UUID.
    
    Note: This requires knowing the correct API endpoint for job creation.
    Adjust the endpoint and payload structure as needed.
    """
    # This is a placeholder - adjust based on your actual API
    endpoint = f"{API_BASE_URL}/matcher-ai/api/v1/jobs"
    
    payload = {
        "title": jd.get("title"),
        "description": jd.get("job_description_plain") or jd.get("search_text"),
        "company_name": jd.get("company_name"),
        "skills": jd.get("skills", []),
        "must_have_skills": jd.get("must_have_skills", []),
        "experience_level": jd.get("experience_level"),
        "experience_years_min": jd.get("experience_years_min"),
        "experience_years_max": jd.get("experience_years_max"),
        "location": jd.get("location"),
        "remote_policy": jd.get("remote_policy"),
        "contract_type": jd.get("contract_type"),
    }
    
    headers = {"Authorization": f"Bearer {token}"}
    
    try:
        response = httpx.post(
            endpoint,
            json=payload,
            headers=headers,
            timeout=60.0,
        )
        response.raise_for_status()
        result = response.json()
        return result.get("id") or result.get("job_id")
    except Exception as e:
        print(f"Failed to create job '{jd.get('title')}': {e}")
        return None


# =============================================================================
# Label Sync Commands
# =============================================================================

async def sync_labels_to_vespa(
    grades: dict[str, dict[str, int]],
    id_mapping: dict[str, dict],
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    Sync labels from grades.json to Vespa candidates.
    
    The grades format is:
    {
        "jd-shortid": {"candidate_uuid": grade, ...},
        ...
    }
    """
    updates = []
    skipped = []
    
    for short_id, candidate_grades in grades.items():
        mapping_entry = id_mapping.get(short_id)
        if not mapping_entry:
            skipped.append(f"{short_id}: no mapping entry")
            continue
        
        vespa_uuid = mapping_entry.get("vespa_uuid")
        if not vespa_uuid:
            skipped.append(f"{short_id}: no vespa_uuid in mapping")
            continue
        
        for candidate_id, grade in candidate_grades.items():
            updates.append({
                "job_id": vespa_uuid,
                "job_short_id": short_id,
                "candidate_id": candidate_id,
                "label": grade,
            })
    
    print(f"Prepared {len(updates)} label updates")
    if skipped:
        print(f"Skipped {len(skipped)} entries:")
        for s in skipped[:10]:
            print(f"  - {s}")
    
    if dry_run:
        print("\n[DRY-RUN] Would update labels:")
        for u in updates[:10]:
            print(f"  - {u['candidate_id']} -> label={u['label']} (job: {u['job_short_id']})")
        return {"success": len(updates), "failed": 0, "errors": [], "dry_run": True}
    
    # Actually update Vespa
    timeout = httpx.Timeout(30.0)
    errors = []
    success = 0
    
    async with httpx.AsyncClient(timeout=timeout) as client:
        for update in updates:
            url = f"{VESPA_URL}/document/v1/{VESPA_NAMESPACE}/candidate/docid/{update['candidate_id']}"
            payload = {"fields": {"label": {"assign": update["label"]}}}
            
            try:
                response = await client.put(url, json=payload, params={"create": "false"})
                if response.status_code in (200, 202):
                    success += 1
                else:
                    errors.append(f"{update['candidate_id']}: {response.status_code}")
            except Exception as e:
                errors.append(f"{update['candidate_id']}: {e}")
    
    return {"success": success, "failed": len(errors), "errors": errors}


# =============================================================================
# Search Candidates Commands
# =============================================================================

def search_candidates_for_job(
    job_uuid: str,
    token: str,
    limit: int = 100,
    experience_level: str | None = None,
) -> dict | None:
    """Call search-candidates API for a specific job."""
    endpoint = f"{VESPA_URL}/api/v1/jobs/{job_uuid}/search-candidates"
    
    headers = {"Authorization": f"Bearer {token}"}
    payload = {"limit": limit}
    if experience_level:
        payload["experience_level"] = experience_level
    
    try:
        response = httpx.post(
            endpoint,
            json=payload,
            headers=headers,
            timeout=60.0,
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"Failed to search candidates for job {job_uuid}: {e}")
        return None


def search_all_jobs(
    id_mapping: dict[str, dict],
    output_dir: Path,
    limit: int = 100,
) -> dict[str, Any]:
    """Search candidates for all mapped jobs and save results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get token
    print("Authenticating...")
    token = get_access_token()
    
    results = {}
    success = 0
    failed = 0
    
    for short_id, entry in id_mapping.items():
        vespa_uuid = entry.get("vespa_uuid")
        if not vespa_uuid:
            print(f"Skipping {short_id}: no vespa_uuid")
            continue
        
        print(f"Searching candidates for {short_id} ({entry.get('title')})...")
        
        result = search_candidates_for_job(
            job_uuid=vespa_uuid,
            token=token,
            limit=limit,
            experience_level=entry.get("experience_level"),
        )
        
        if result:
            # Save individual result
            output_file = output_dir / f"{short_id}.json"
            with output_file.open("w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
            
            results[short_id] = {
                "vespa_uuid": vespa_uuid,
                "title": entry.get("title"),
                "candidates_count": len(result.get("candidates", [])),
                "output_file": str(output_file),
            }
            success += 1
        else:
            failed += 1
    
    # Save summary
    summary = {
        "total_jobs": len(id_mapping),
        "success": success,
        "failed": failed,
        "results": results,
    }
    
    summary_file = output_dir / "search_summary.json"
    with summary_file.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nCompleted: {success} successful, {failed} failed")
    print(f"Results saved to {output_dir}")
    
    return summary


# =============================================================================
# CLI
# =============================================================================

def cmd_map_ids(args: argparse.Namespace) -> int:
    """Handle map-ids command."""
    mapping = create_manual_id_mapping(
        jd_normalized_path=args.jd_normalized,
        vespa_jobs_path=args.vespa_jobs,
        output_path=args.output,
    )
    return 0


def cmd_sync_labels(args: argparse.Namespace) -> int:
    """Handle sync-labels command."""
    # Load grades
    with args.grades.open("r", encoding="utf-8") as f:
        grades = json.load(f)
    
    # Load ID mapping
    with args.id_mapping.open("r", encoding="utf-8") as f:
        id_mapping = json.load(f)
    
    result = asyncio.run(
        sync_labels_to_vespa(
            grades=grades,
            id_mapping=id_mapping,
            dry_run=args.dry_run,
        )
    )
    
    print(f"\nResults: Success={result['success']}, Failed={result['failed']}")
    if result.get("errors"):
        print("Errors:")
        for err in result["errors"][:10]:
            print(f"  - {err}")
    
    return 0 if result["failed"] == 0 else 1


def cmd_search_candidates(args: argparse.Namespace) -> int:
    """Handle search-candidates command."""
    # Load ID mapping
    with args.id_mapping.open("r", encoding="utf-8") as f:
        id_mapping = json.load(f)
    
    search_all_jobs(
        id_mapping=id_mapping,
        output_dir=args.output_dir,
        limit=args.limit,
    )
    
    return 0


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="LTR to Vespa Workflow",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # map-ids command
    map_parser = subparsers.add_parser(
        "map-ids",
        help="Create ID mapping between LTR short IDs and Vespa UUIDs",
    )
    map_parser.add_argument(
        "--jd-normalized",
        type=Path,
        required=True,
        help="Path to jd_normalized.jsonl from Phase 1",
    )
    map_parser.add_argument(
        "--vespa-jobs",
        type=Path,
        help="Path to jobs.json with Vespa job UUIDs (for title matching)",
    )
    map_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/ltr_output/jd_id_mapping.json"),
        help="Output path for ID mapping file",
    )
    map_parser.set_defaults(func=cmd_map_ids)
    
    # sync-labels command
    sync_parser = subparsers.add_parser(
        "sync-labels",
        help="Sync LTR labels to Vespa candidates",
    )
    sync_parser.add_argument(
        "--grades",
        type=Path,
        required=True,
        help="Path to grades.json from Phase 3",
    )
    sync_parser.add_argument(
        "--id-mapping",
        type=Path,
        required=True,
        help="Path to ID mapping file",
    )
    sync_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print updates without writing to Vespa",
    )
    sync_parser.set_defaults(func=cmd_sync_labels)
    
    # search-candidates command
    search_parser = subparsers.add_parser(
        "search-candidates",
        help="Call search-candidates API for all mapped jobs",
    )
    search_parser.add_argument(
        "--id-mapping",
        type=Path,
        required=True,
        help="Path to ID mapping file",
    )
    search_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/ltr_output/search_results"),
        help="Directory to save search results",
    )
    search_parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Max candidates per job (default: 100)",
    )
    search_parser.set_defaults(func=cmd_search_candidates)
    
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
