"""Phase 3 CLI: Pairwise LTR Data Generation with LLM-based labeling.

Usage:
    python -m ltr_pipeline.phase3_labeling.run_phase3 [options]

Options:
    --jd-input PATH       Path to normalized JD JSONL
    --cv-input PATH       Path to normalized CV JSONL
    --mapping-input PATH  Path to JD-CV mapping JSON (from Phase 2)
    --output-dir PATH     Output directory
    --sample-jds N        Sample N JDs (default: all)
    --top-k N             Top-K candidates per JD for labeling
    --use-llm             Use actual LLM for comparisons (vs mock)
    --jd-vespa PATH       Path to jd_vespa.json for ID mapping (normalized -> Vespa UUID)
    --resume              Resume from checkpoint
    --verbose             Enable verbose logging

The --jd-vespa option enables automatic mapping of normalized job IDs (e.g., jd-b8dc94609c01)
to Vespa UUIDs (e.g., 3c031b64-c31b-459a-b3f7-41fcae00eb39) in the grades.json output.
"""

import argparse
import csv
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from tqdm import tqdm

from ltr_pipeline.config import get_config
from ltr_pipeline.domain.entities import NormalizedCandidate, NormalizedJob
from ltr_pipeline.infra.checkpoint import CheckpointManager
from ltr_pipeline.phase3_labeling.grade_converter import GradeConverter
from ltr_pipeline.phase3_labeling.llm_judge import LLMJudge
from ltr_pipeline.phase3_labeling.pair_sampler import ComparisonPair, SparsePairSampler
from ltr_pipeline.phase3_labeling.score_accumulator import ScoreAccumulator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _get_phase3_gemini_service() -> Any:
    """Load Gemini client from app code, or use standalone fallback.

    Standalone mode reads:
    - GOOGLE_APPLICATION_CREDENTIALS
    - GOOGLE_CLOUD_LOCATION (defaults to "us-central1")
    - GOOGLE_CLOUD_PROJECT (optional; falls back to credentials project)
    """
    try:
        # Preferred path when running inside agent-cv-parser.
        from src.infra.llm.gemini import get_gemini_service

        return get_gemini_service()
    except ModuleNotFoundError:
        logger.info(
            "Using standalone Gemini client (src.infra.llm.gemini not available)"
        )

    class StandaloneGeminiService:
        def __init__(self) -> None:
            self._llm = None
            self.creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
            self.location = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
            self.project_id = os.getenv("GOOGLE_CLOUD_PROJECT", "")
            self.model_name = "gemini-2.5-flash-lite"

        def _get_llm(self) -> Any:
            if self._llm is not None:
                return self._llm

            if not self.creds_path:
                raise RuntimeError(
                    "GOOGLE_APPLICATION_CREDENTIALS is required for --use-llm."
                )
            if not os.path.exists(self.creds_path):
                raise RuntimeError(
                    f"Credentials file not found: {os.path.abspath(self.creds_path)}"
                )

            from google.oauth2 import service_account
            from langchain_google_vertexai import ChatVertexAI

            credentials = service_account.Credentials.from_service_account_file(
                self.creds_path
            )
            project_id = self.project_id or credentials.project_id
            self._llm = ChatVertexAI(
                model_name=self.model_name,
                temperature=0.2,
                credentials=credentials,
                project=project_id,
                location=self.location,
            )
            return self._llm

        async def generate_response(self, messages: list[Any], **kwargs: Any) -> Any:
            llm = self._get_llm()
            params: dict[str, Any] = {"max_output_tokens": 8192}
            if kwargs.get("json_mode"):
                params["response_mime_type"] = "application/json"
            return await llm.bind(**params).ainvoke(messages)

    return StandaloneGeminiService()


def load_normalized_data(
    jd_path: Path,
    cv_path: Path,
) -> tuple[list[NormalizedJob], list[NormalizedCandidate]]:
    """Load normalized JDs and CVs.

    Args:
        jd_path: Path to JD JSONL.
        cv_path: Path to CV JSONL.

    Returns:
        Tuple of (jobs, candidates) lists.
    """
    jobs = []
    with open(jd_path, "r", encoding="utf-8") as f:
        for line in f:
            jobs.append(NormalizedJob(**json.loads(line)))

    candidates = []
    with open(cv_path, "r", encoding="utf-8") as f:
        for line in f:
            candidates.append(NormalizedCandidate(**json.loads(line)))

    logger.info(f"Loaded {len(jobs)} JDs and {len(candidates)} CVs")
    return jobs, candidates


def load_mapping(mapping_path: Path) -> dict[str, Any]:
    """Load JD-CV mapping from Phase 2.

    Args:
        mapping_path: Path to mapping JSON.

    Returns:
        Mapping data dictionary.
    """
    with open(mapping_path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_features(
    job: NormalizedJob,
    candidate: NormalizedCandidate,
    similarity_score: float,
) -> dict[str, Any]:
    """Extract LTR features for a job-candidate pair.

    Args:
        job: Job entity.
        candidate: Candidate entity.
        similarity_score: Semantic similarity score.

    Returns:
        Dict of feature names to values.
    """
    # Calculate skill overlaps
    job_skills = set(s.lower() for s in job.skills)
    must_have = set(s.lower() for s in job.must_have_skills)
    nice_to_have = set(s.lower() for s in job.nice_to_have_skills)
    candidate_skills = set(s.lower() for s in candidate.skills)

    skills_overlap = len(job_skills & candidate_skills)
    must_have_overlap = len(must_have & candidate_skills)
    nice_to_have_overlap = len(nice_to_have & candidate_skills)

    # Calculate ratios
    skills_ratio = skills_overlap / max(1, len(job_skills))
    must_have_ratio = must_have_overlap / max(1, len(must_have))
    nice_to_have_ratio = nice_to_have_overlap / max(1, len(nice_to_have))

    # Experience match
    cand_years = candidate.years_of_experience or 0
    job_min = job.experience_years_min or 0
    job_max = job.experience_years_max or 100

    years_in_range = int(job_min <= cand_years <= job_max)
    years_diff = abs(cand_years - job_min) if cand_years < job_min else max(0, cand_years - job_max)

    # Experience level match
    cand_level_num = candidate.experience_level.to_numeric() if candidate.experience_level else 1
    job_level_num = job.experience_level.to_numeric() if job.experience_level else 1
    level_match = int(cand_level_num == job_level_num)
    level_diff = abs(cand_level_num - job_level_num)

    # Education match
    cand_edu_num = candidate.highest_education_level.to_numeric() if candidate.highest_education_level else 1
    job_edu_num = job.education_level.to_numeric() if job.education_level else 1
    edu_meets_requirement = int(cand_edu_num >= job_edu_num)

    # Location/remote match
    same_country = int(candidate.residence_country_code == job.country_code) if job.country_code else 0
    same_continent = int(candidate.continent == job.continent) if job.continent else 0
    remote_compatible = int(candidate.open_to_remote and job.remote_policy in ["FULLY_REMOTE", "HYBRID"])

    # Domain match
    job_domains = set(d.lower() for d in job.domain_tags) if job.domain_tags else set()
    cand_domains = set(d.lower() for d in candidate.domain_tags) if candidate.domain_tags else set()
    domain_overlap = len(job_domains & cand_domains)
    domain_ratio = domain_overlap / max(1, len(job_domains))

    return {
        # IDs
        "job_id": job.id,
        "candidate_id": candidate.id,
        # Skill features
        "skills_overlap_count": skills_overlap,
        "skills_overlap_ratio": skills_ratio,
        "must_have_count": must_have_overlap,
        "must_have_ratio": must_have_ratio,
        "nice_to_have_count": nice_to_have_overlap,
        "nice_to_have_ratio": nice_to_have_ratio,
        "candidate_skills_count": len(candidate.skills),
        "job_skills_count": len(job_skills),
        # Experience features
        "candidate_years": cand_years,
        "job_years_min": job_min,
        "job_years_max": job_max,
        "years_in_range": years_in_range,
        "years_diff": years_diff,
        "candidate_level_num": cand_level_num,
        "job_level_num": job_level_num,
        "level_match": level_match,
        "level_diff": level_diff,
        # Education features
        "candidate_edu_num": cand_edu_num,
        "job_edu_num": job_edu_num,
        "edu_meets_requirement": edu_meets_requirement,
        # Location features
        "same_country": same_country,
        "same_continent": same_continent,
        "candidate_open_remote": int(candidate.open_to_remote),
        "remote_compatible": remote_compatible,
        # Domain features
        "domain_overlap_count": domain_overlap,
        "domain_overlap_ratio": domain_ratio,
        # Semantic similarity
        "embedding_similarity": similarity_score,
    }


def load_vespa_id_mapping(jd_vespa_path: Path | None) -> dict[str, str]:
    """Load mapping from normalized IDs to Vespa UUIDs.

    Args:
        jd_vespa_path: Path to jd_vespa.json file.

    Returns:
        Dict mapping id_normalized -> id (Vespa UUID).
    """
    if not jd_vespa_path or not jd_vespa_path.exists():
        return {}

    with open(jd_vespa_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    mapping = {}
    for job in data.get("jobs", []):
        if "id_normalized" in job and "id" in job:
            mapping[job["id_normalized"]] = job["id"]

    logger.info(f"Loaded {len(mapping)} Vespa ID mappings from {jd_vespa_path}")
    return mapping


def run_phase3(
    jd_input: Path | None = None,
    cv_input: Path | None = None,
    mapping_input: Path | None = None,
    output_dir: Path | None = None,
    sample_jds: int | None = None,
    top_k: int = 100,
    use_llm: bool = False,
    resume: bool = True,
    jd_vespa: Path | None = None,
) -> dict[str, Any]:
    """Run Phase 3: Pairwise LTR Data Generation.

    Args:
        jd_input: Path to normalized JD JSONL.
        cv_input: Path to normalized CV JSONL.
        mapping_input: Path to JD-CV mapping JSON.
        output_dir: Output directory.
        sample_jds: Number of JDs to sample (None for all).
        top_k: Top-K candidates per JD for labeling.
        use_llm: Whether to use actual LLM (vs mock).
        resume: Whether to resume from checkpoint.
        jd_vespa: Path to jd_vespa.json for ID mapping (normalized -> Vespa UUID).

    Returns:
        Dict with phase results.
    """
    config = get_config()

    jd_input = jd_input or (config.phase1_output_dir / "jd_normalized.jsonl")
    cv_input = cv_input or (config.phase1_output_dir / "cv_normalized.jsonl")
    mapping_input = mapping_input or (config.phase2_output_dir / "jd_cv_mapping.json")
    output_dir = output_dir or config.phase3_output_dir

    # Load Vespa ID mapping if provided (or try default location)
    jd_vespa = jd_vespa or (config.phase1_output_dir / "jd_vespa.json")
    vespa_id_mapping = load_vespa_id_mapping(jd_vespa)

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"

    results: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "jd_input": str(jd_input),
            "cv_input": str(cv_input),
            "mapping_input": str(mapping_input),
            "output_dir": str(output_dir),
            "sample_jds": sample_jds,
            "top_k": top_k,
            "use_llm": use_llm,
        },
    }

    # Step 3.1: Load data
    logger.info("=" * 60)
    logger.info("PHASE 3.1: Loading data")
    logger.info("=" * 60)

    jobs, candidates = load_normalized_data(jd_input, cv_input)
    mapping_data = load_mapping(mapping_input)

    # Build lookup dicts
    job_by_id = {j.id: j for j in jobs}
    candidate_by_id = {c.id: c for c in candidates}

    # Get selections from mapping
    selections = mapping_data.get("selections", [])

    # Sample JDs if requested
    if sample_jds and sample_jds < len(selections):
        import random
        selections = random.sample(selections, sample_jds)
        logger.info(f"Sampled {sample_jds} JDs from {len(mapping_data.get('selections', []))}")

    results["data_loaded"] = {
        "num_jobs": len(jobs),
        "num_candidates": len(candidates),
        "num_selections": len(selections),
    }

    # Step 3.2: Initialize components
    logger.info("")
    logger.info("=" * 60)
    logger.info("PHASE 3.2: Sampling pairs")
    logger.info("=" * 60)

    sampler = SparsePairSampler(
        neighbor_count=config.neighbor_comparisons,
        hard_negative_count=config.hard_negative_comparisons,
        hard_negative_top_k=config.hard_negative_top_k,
        seed=42,
    )

    checkpoint = CheckpointManager(checkpoint_dir)
    if not resume:
        checkpoint.reset()

    # Generate all pairs
    all_pairs: list[ComparisonPair] = []

    for selection in selections:
        job_id = selection["job_id"]
        job_idx = selection["job_index"]

        # Get top-K candidates for this job
        candidates_list = selection["candidates"][:top_k]

        # Convert to format expected by sampler
        cv_tuples = [
            (c["cv_id"], c["cv_index"], c["similarity"])
            for c in candidates_list
        ]

        pairs = sampler.sample_pairs_for_job(job_id, job_idx, cv_tuples)
        all_pairs.extend(pairs)

    # Filter out already processed pairs
    pending_pairs = [p for p in all_pairs if not checkpoint.is_processed(p.pair_id)]

    logger.info(f"Total pairs: {len(all_pairs)}")
    logger.info(f"Pending pairs: {len(pending_pairs)}")

    results["pairs"] = {
        "total": len(all_pairs),
        "pending": len(pending_pairs),
        "already_processed": len(all_pairs) - len(pending_pairs),
    }

    # Step 3.3: Run comparisons
    logger.info("")
    logger.info("=" * 60)
    logger.info("PHASE 3.3: Running pairwise comparisons")
    logger.info("=" * 60)

    llm_client = None
    if use_llm:
        # Late load: supports both agent-cv-parser and standalone dataset repo.
        llm_client = _get_phase3_gemini_service()
        logger.info("Using Gemini LLM for pairwise comparisons")

    judge = LLMJudge(
        llm_client=llm_client,
        max_concurrent=config.llm_max_concurrent,
        rate_limit_delay=config.llm_rate_limit_delay,
    )

    accumulator = ScoreAccumulator(
        weight_high=config.confidence_weight_high,
        weight_medium=config.confidence_weight_medium,
        weight_low=config.confidence_weight_low,
    )

    # Load previous results if resuming
    if resume:
        prev_results = checkpoint.load_results()
        for r in prev_results:
            from ltr_pipeline.phase3_labeling.llm_judge import ComparisonResult, Confidence
            result = ComparisonResult(
                pair_id=r["pair_id"],
                job_id=r["job_id"],
                candidate_a_id=r["candidate_a_id"],
                candidate_b_id=r["candidate_b_id"],
                winner=r["winner"],
                confidence=Confidence(r["confidence"]),
                reasons=r["reasons"],
                must_have_coverage_a=r["must_have_coverage_a"],
                must_have_coverage_b=r["must_have_coverage_b"],
                error=r.get("error"),
            )
            accumulator.add_comparison(result)
        logger.info(f"Loaded {len(prev_results)} previous results")

    # Process pending pairs
    checkpoint.set_metadata("total_items", len(all_pairs))

    for i, pair in enumerate(tqdm(pending_pairs, desc="Comparing pairs")):
        # Get job and candidates
        job = job_by_id.get(pair.job_id)
        cand_a = candidate_by_id.get(pair.candidate_a_id)
        cand_b = candidate_by_id.get(pair.candidate_b_id)

        if not job or not cand_a or not cand_b:
            logger.warning(f"Missing data for pair {pair.pair_id}")
            continue

        # Run comparison (sync mode for simplicity)
        result = judge.compare_pair_sync(pair, job, cand_a, cand_b)

        # Update accumulator
        accumulator.add_comparison(result)

        # Save to checkpoint
        checkpoint.append_result(result.to_dict())
        checkpoint.mark_processed(pair.pair_id)

        # Periodic checkpoint save
        if (i + 1) % config.checkpoint_interval == 0:
            checkpoint.save()

    # Final checkpoint save
    checkpoint.save()

    # Step 3.4: Convert to grades
    logger.info("")
    logger.info("=" * 60)
    logger.info("PHASE 3.4: Converting scores to grades")
    logger.info("=" * 60)

    converter = GradeConverter(
        grade_3_percentile=config.grade_3_percentile,
        grade_2_percentile=config.grade_2_percentile,
        grade_1_percentile=config.grade_1_percentile,
    )

    all_rankings = accumulator.get_all_rankings()
    all_grades = converter.convert_all_jobs(all_rankings)

    grade_stats = converter.get_grade_statistics(all_grades)
    results["grades"] = grade_stats

    # Save scores
    scores_path = output_dir / "candidate_scores.json"
    with open(scores_path, "w", encoding="utf-8") as f:
        json.dump(accumulator.to_dict(), f, indent=2)

    # Save grades (with Vespa UUIDs if mapping available)
    grades_path = output_dir / "grades.json"
    if vespa_id_mapping:
        # Map normalized IDs to Vespa UUIDs
        grades_with_vespa_ids = {}
        for norm_id, candidate_grades in all_grades.items():
            vespa_uuid = vespa_id_mapping.get(norm_id, norm_id)
            grades_with_vespa_ids[vespa_uuid] = candidate_grades
        with open(grades_path, "w", encoding="utf-8") as f:
            json.dump(grades_with_vespa_ids, f, indent=2)
        logger.info(f"Saved grades with Vespa UUIDs (mapped {len(vespa_id_mapping)} IDs)")
    else:
        with open(grades_path, "w", encoding="utf-8") as f:
            json.dump(all_grades, f, indent=2)

    # Step 3.5: Generate final LTR dataset
    logger.info("")
    logger.info("=" * 60)
    logger.info("PHASE 3.5: Generating final LTR dataset")
    logger.info("=" * 60)

    # Build similarity lookup from selections
    similarity_lookup: dict[str, dict[str, float]] = {}
    for selection in mapping_data.get("selections", []):
        job_id = selection["job_id"]
        similarity_lookup[job_id] = {
            c["cv_id"]: c["similarity"] for c in selection["candidates"]
        }

    # Generate CSV with features and labels
    dataset_path = output_dir / "ltr_dataset_final.csv"

    rows = []
    for job_id, job_grades in all_grades.items():
        job = job_by_id.get(job_id)
        if not job:
            continue

        job_sims = similarity_lookup.get(job_id, {})

        for candidate_id, grade in job_grades.items():
            candidate = candidate_by_id.get(candidate_id)
            if not candidate:
                continue

            similarity = job_sims.get(candidate_id, 0.0)
            features = extract_features(job, candidate, similarity)
            features["label"] = grade
            rows.append(features)

    # Write CSV
    if rows:
        fieldnames = list(rows[0].keys())
        with open(dataset_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    results["dataset"] = {
        "total_rows": len(rows),
        "output_path": str(dataset_path),
    }

    # Save phase results
    results_path = output_dir / "phase3_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info("")
    logger.info("=" * 60)
    logger.info("PHASE 3 COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Pairs compared: {len(all_pairs) - len(pending_pairs) + len(pending_pairs)}")
    logger.info(f"Dataset rows: {len(rows)}")
    logger.info(f"Grade distribution: {grade_stats}")
    logger.info(f"Results saved to: {results_path}")

    return results


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Phase 3: Pairwise LTR Data Generation"
    )
    parser.add_argument(
        "--jd-input",
        type=Path,
        help="Path to normalized JD JSONL",
    )
    parser.add_argument(
        "--cv-input",
        type=Path,
        help="Path to normalized CV JSONL",
    )
    parser.add_argument(
        "--mapping-input",
        type=Path,
        help="Path to JD-CV mapping JSON (from Phase 2)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory",
    )
    parser.add_argument(
        "--sample-jds",
        type=int,
        help="Sample N JDs (default: all)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=100,
        help="Top-K candidates per JD for labeling",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Use actual LLM for comparisons (vs mock)",
    )
    parser.add_argument(
        "--jd-vespa",
        type=Path,
        help="Path to jd_vespa.json for mapping normalized IDs to Vespa UUIDs",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Don't resume from checkpoint",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        run_phase3(
            jd_input=args.jd_input,
            cv_input=args.cv_input,
            mapping_input=args.mapping_input,
            output_dir=args.output_dir,
            sample_jds=args.sample_jds,
            top_k=args.top_k,
            use_llm=args.use_llm,
            resume=not args.no_resume,
            jd_vespa=args.jd_vespa,
        )
        return 0
    except Exception as e:
        logger.error(f"Phase 3 failed: {e}")
        raise


if __name__ == "__main__":
    sys.exit(main())
