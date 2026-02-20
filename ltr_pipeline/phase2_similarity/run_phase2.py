"""Phase 2 CLI: Similarity-Based Grouping (JD → Top CVs).

Usage:
    python -m ltr_pipeline.phase2_similarity.run_phase2 [options]

Options:
    --jd-input PATH      Path to normalized JD JSONL (from Phase 1)
    --cv-input PATH      Path to normalized CV JSONL (from Phase 1)
    --output-dir PATH    Output directory
    --top-k N            Top-K candidates per JD (default: 200)
    --limit N            Limit number of JDs to process
    --use-cache          Use cached embeddings if available
    --verbose            Enable verbose logging
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from ltr_pipeline.config import get_config
from ltr_pipeline.domain.entities import NormalizedCandidate, NormalizedJob
from ltr_pipeline.phase2_similarity.candidate_selector import CandidateSelector
from ltr_pipeline.phase2_similarity.embedding_generator import BatchEmbeddingGenerator
from ltr_pipeline.phase2_similarity.similarity_calculator import SimilarityCalculator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_normalized_jds(path: Path, limit: int | None = None) -> list[NormalizedJob]:
    """Load normalized JDs from JSONL file.

    Args:
        path: Path to JSONL file.
        limit: Optional limit on number of records.

    Returns:
        List of NormalizedJob objects.
    """
    jobs = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            data = json.loads(line)
            jobs.append(NormalizedJob(**data))

    logger.info(f"Loaded {len(jobs)} normalized JDs from {path}")
    return jobs


def load_normalized_cvs(path: Path, limit: int | None = None) -> list[NormalizedCandidate]:
    """Load normalized CVs from JSONL file.

    Args:
        path: Path to JSONL file.
        limit: Optional limit on number of records.

    Returns:
        List of NormalizedCandidate objects.
    """
    candidates = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            data = json.loads(line)
            candidates.append(NormalizedCandidate(**data))

    logger.info(f"Loaded {len(candidates)} normalized CVs from {path}")
    return candidates


def run_phase2(
    jd_input: Path | None = None,
    cv_input: Path | None = None,
    output_dir: Path | None = None,
    top_k: int = 200,
    jd_limit: int | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Run Phase 2: Similarity-Based Grouping.

    Args:
        jd_input: Path to normalized JD JSONL.
        cv_input: Path to normalized CV JSONL.
        output_dir: Output directory.
        top_k: Top-K candidates per JD.
        jd_limit: Optional limit on JDs to process.
        use_cache: Whether to use cached embeddings.

    Returns:
        Dict with phase results.
    """
    config = get_config()

    jd_input = jd_input or (config.phase1_output_dir / "jd_normalized.jsonl")
    cv_input = cv_input or (config.phase1_output_dir / "cv_normalized.jsonl")
    output_dir = output_dir or config.phase2_output_dir

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "jd_input": str(jd_input),
            "cv_input": str(cv_input),
            "output_dir": str(output_dir),
            "top_k": top_k,
            "jd_limit": jd_limit,
            "use_cache": use_cache,
        },
    }

    # Step 2.1: Load normalized data
    logger.info("=" * 60)
    logger.info("PHASE 2.1: Loading normalized data")
    logger.info("=" * 60)

    jobs = load_normalized_jds(jd_input, limit=jd_limit)
    candidates = load_normalized_cvs(cv_input)

    results["data_loaded"] = {
        "num_jobs": len(jobs),
        "num_candidates": len(candidates),
    }

    # Step 2.2: Generate embeddings
    logger.info("")
    logger.info("=" * 60)
    logger.info("PHASE 2.2: Generating embeddings")
    logger.info("=" * 60)

    embedding_generator = BatchEmbeddingGenerator(
        model_name=config.embedding_model,
        batch_size=config.embedding_batch_size,
    )

    jd_embeddings_path = output_dir / "jd_embeddings.npy" if use_cache else None
    cv_embeddings_path = output_dir / "cv_embeddings.npy" if use_cache else None

    jd_embeddings = embedding_generator.generate_jd_embeddings(
        jobs, cache_path=jd_embeddings_path
    )
    cv_embeddings = embedding_generator.generate_cv_embeddings(
        candidates, cache_path=cv_embeddings_path
    )

    results["embeddings"] = {
        "jd_shape": list(jd_embeddings.shape),
        "cv_shape": list(cv_embeddings.shape),
        "dimension": embedding_generator.dimension,
    }

    # Step 2.3: Compute similarities
    logger.info("")
    logger.info("=" * 60)
    logger.info("PHASE 2.3: Computing similarities")
    logger.info("=" * 60)

    similarity_calculator = SimilarityCalculator(batch_size=config.similarity_batch_size)

    similarity_matrix = similarity_calculator.compute_all_similarities(
        jd_embeddings, cv_embeddings
    )

    # Save sparse similarity matrix (optional)
    similarity_path = output_dir / "similarity_matrix.npz"
    similarity_calculator.save_similarity_matrix(
        similarity_matrix, similarity_path, threshold=0.3
    )

    results["similarity"] = {
        "matrix_shape": list(similarity_matrix.shape),
        "total_comparisons": int(similarity_matrix.size),
        "avg_similarity": float(similarity_matrix.mean()),
        "max_similarity": float(similarity_matrix.max()),
        "min_similarity": float(similarity_matrix.min()),
    }

    # Step 2.4: Select top-K candidates per JD
    logger.info("")
    logger.info("=" * 60)
    logger.info("PHASE 2.4: Selecting top-K candidates")
    logger.info("=" * 60)

    jd_to_cvs = similarity_calculator.select_top_k_per_jd(similarity_matrix, k=top_k)

    # Build and save candidate selections
    selector = CandidateSelector(jobs, candidates)
    selections = selector.build_selections(jd_to_cvs)

    mapping_path = output_dir / "jd_cv_mapping.json"
    selector.save_mapping(selections, mapping_path)

    stats = selector.get_statistics(selections)
    results["selections"] = stats

    # Save phase results
    results_path = output_dir / "phase2_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info("")
    logger.info("=" * 60)
    logger.info("PHASE 2 COMPLETE")
    logger.info("=" * 60)
    logger.info(f"JDs processed: {len(jobs)}")
    logger.info(f"CVs processed: {len(candidates)}")
    logger.info(f"Total JD-CV pairs: {stats.get('total_pairs', 0):,}")
    logger.info(f"Avg candidates per JD: {stats.get('avg_candidates_per_job', 0):.1f}")
    logger.info(f"Results saved to: {results_path}")

    return results


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Phase 2: Similarity-Based Grouping (JD → Top CVs)"
    )
    parser.add_argument(
        "--jd-input",
        type=Path,
        help="Path to normalized JD JSONL (from Phase 1)",
    )
    parser.add_argument(
        "--cv-input",
        type=Path,
        help="Path to normalized CV JSONL (from Phase 1)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=200,
        help="Top-K candidates per JD (default: 200)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit number of JDs to process",
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        default=True,
        help="Use cached embeddings if available",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Don't use cached embeddings",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    use_cache = args.use_cache and not args.no_cache

    try:
        run_phase2(
            jd_input=args.jd_input,
            cv_input=args.cv_input,
            output_dir=args.output_dir,
            top_k=args.top_k,
            jd_limit=args.limit,
            use_cache=use_cache,
        )
        return 0
    except Exception as e:
        logger.error(f"Phase 2 failed: {e}")
        raise


if __name__ == "__main__":
    sys.exit(main())
