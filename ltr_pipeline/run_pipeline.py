"""Full LTR Pipeline Orchestrator.

Runs all three phases in sequence:
1. Phase 1: Dataset Validation & Normalization
2. Phase 2: Similarity-Based Grouping
3. Phase 3: Pairwise LTR Data Generation

Usage:
    python -m ltr_pipeline.run_pipeline [options]

Options:
    --jd-input PATH       Path to JD dataset
    --cv-input PATH       Path to CV dataset
    --output-dir PATH     Base output directory
    --sample-jds N        Sample N JDs for Phase 3
    --top-k N             Top-K candidates per JD
    --skip-phase1         Skip Phase 1 (use existing normalized data)
    --skip-phase2         Skip Phase 2 (use existing similarity data)
    --use-llm             Use actual LLM for comparisons
    --verbose             Enable verbose logging
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from ltr_pipeline.config import get_config
from ltr_pipeline.phase1_validation.run_phase1 import run_phase1
from ltr_pipeline.phase2_similarity.run_phase2 import run_phase2
from ltr_pipeline.phase3_labeling.run_phase3 import run_phase3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def run_full_pipeline(
    jd_input: Path | None = None,
    cv_input: Path | None = None,
    output_dir: Path | None = None,
    jd_limit: int | None = None,
    sample_jds: int | None = None,
    top_k: int = 200,
    skip_phase1: bool = False,
    skip_phase2: bool = False,
    use_llm: bool = False,
    jd_vespa: Path | None = None,
) -> dict[str, Any]:
    """Run the complete LTR pipeline.

    Args:
        jd_input: Path to JD dataset (JSONL).
        cv_input: Path to CV dataset (JSONL).
        output_dir: Base output directory.
        jd_limit: Limit JDs processed in Phase 1/2.
        sample_jds: Sample JDs for Phase 3.
        top_k: Top-K candidates per JD.
        skip_phase1: Skip Phase 1 if normalized data exists.
        skip_phase2: Skip Phase 2 if similarity data exists.
        use_llm: Use actual LLM for comparisons.
        jd_vespa: Path to jd_vespa.json for mapping normalized IDs to Vespa UUIDs.

    Returns:
        Dict with all phase results.
    """
    config = get_config()
    start_time = datetime.now()

    jd_input = jd_input or config.jd_input_path
    cv_input = cv_input or config.cv_input_path
    output_dir = output_dir or config.output_dir

    results: dict[str, Any] = {
        "start_time": start_time.isoformat(),
        "config": {
            "jd_input": str(jd_input),
            "cv_input": str(cv_input),
            "output_dir": str(output_dir),
            "jd_limit": jd_limit,
            "sample_jds": sample_jds,
            "top_k": top_k,
            "skip_phase1": skip_phase1,
            "skip_phase2": skip_phase2,
            "use_llm": use_llm,
            "jd_vespa": str(jd_vespa) if jd_vespa else None,
        },
    }

    logger.info("=" * 70)
    logger.info("LTR DATASET GENERATION PIPELINE")
    logger.info("=" * 70)
    logger.info(f"JD Input: {jd_input}")
    logger.info(f"CV Input: {cv_input}")
    logger.info(f"Output: {output_dir}")
    logger.info("")

    # Phase 1: Validation & Normalization
    if not skip_phase1:
        logger.info("*" * 70)
        logger.info("PHASE 1: DATASET VALIDATION & NORMALIZATION")
        logger.info("*" * 70)

        phase1_results = run_phase1(
            jd_input=jd_input,
            cv_input=cv_input,
            output_dir=output_dir / "phase1_output",
            limit=jd_limit,
        )
        results["phase1"] = phase1_results

        logger.info("")
    else:
        logger.info("Skipping Phase 1 (using existing normalized data)")
        results["phase1"] = {"skipped": True}

    # Phase 2: Similarity-Based Grouping
    if not skip_phase2:
        logger.info("*" * 70)
        logger.info("PHASE 2: SIMILARITY-BASED GROUPING")
        logger.info("*" * 70)

        phase2_results = run_phase2(
            jd_input=output_dir / "phase1_output" / "jd_normalized.jsonl",
            cv_input=output_dir / "phase1_output" / "cv_normalized.jsonl",
            output_dir=output_dir / "phase2_output",
            top_k=top_k,
            jd_limit=jd_limit,
            use_cache=True,
        )
        results["phase2"] = phase2_results

        logger.info("")
    else:
        logger.info("Skipping Phase 2 (using existing similarity data)")
        results["phase2"] = {"skipped": True}

    # Phase 3: Pairwise LTR Data Generation
    logger.info("*" * 70)
    logger.info("PHASE 3: PAIRWISE LTR DATA GENERATION")
    logger.info("*" * 70)

    phase3_results = run_phase3(
        jd_input=output_dir / "phase1_output" / "jd_normalized.jsonl",
        cv_input=output_dir / "phase1_output" / "cv_normalized.jsonl",
        mapping_input=output_dir / "phase2_output" / "jd_cv_mapping.json",
        output_dir=output_dir / "phase3_output",
        sample_jds=sample_jds,
        top_k=top_k,
        use_llm=use_llm,
        resume=True,
        jd_vespa=jd_vespa,
    )
    results["phase3"] = phase3_results

    # Final summary
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    results["end_time"] = end_time.isoformat()
    results["duration_seconds"] = duration

    logger.info("")
    logger.info("=" * 70)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Total duration: {duration:.1f} seconds")
    logger.info(f"Final dataset: {output_dir / 'phase3_output' / 'ltr_dataset_final.csv'}")

    # Save pipeline results
    results_path = output_dir / "pipeline_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info(f"Results saved to: {results_path}")

    return results


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="LTR Dataset Generation Pipeline"
    )
    parser.add_argument(
        "--jd-input",
        type=Path,
        help="Path to JD dataset (JSONL)",
    )
    parser.add_argument(
        "--cv-input",
        type=Path,
        help="Path to CV dataset (JSONL)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Base output directory",
    )
    parser.add_argument(
        "--jd-limit",
        type=int,
        help="Limit JDs processed in Phase 1/2",
    )
    parser.add_argument(
        "--sample-jds",
        type=int,
        help="Sample N JDs for Phase 3",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=200,
        help="Top-K candidates per JD (default: 200)",
    )
    parser.add_argument(
        "--skip-phase1",
        action="store_true",
        help="Skip Phase 1 (use existing normalized data)",
    )
    parser.add_argument(
        "--skip-phase2",
        action="store_true",
        help="Skip Phase 2 (use existing similarity data)",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Use actual LLM for comparisons",
    )
    parser.add_argument(
        "--jd-vespa",
        type=Path,
        help="Path to jd_vespa.json for mapping normalized IDs to Vespa UUIDs in grades.json",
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
        run_full_pipeline(
            jd_input=args.jd_input,
            cv_input=args.cv_input,
            output_dir=args.output_dir,
            jd_limit=args.jd_limit,
            sample_jds=args.sample_jds,
            top_k=args.top_k,
            skip_phase1=args.skip_phase1,
            skip_phase2=args.skip_phase2,
            use_llm=args.use_llm,
            jd_vespa=args.jd_vespa,
        )
        return 0
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    sys.exit(main())
