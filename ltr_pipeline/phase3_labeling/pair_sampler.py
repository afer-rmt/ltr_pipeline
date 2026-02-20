"""Sparse pair sampling for efficient LLM comparison.

Instead of comparing all pairs (O(K^2)), we sample strategically:
- Neighbor comparisons: Compare similar candidates
- Hard negative comparisons: Compare with potentially confusing pairs
"""

import logging
import random
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ComparisonPair:
    """A pair of candidates to compare for a job."""

    job_id: str
    job_index: int
    candidate_a_id: str
    candidate_a_index: int
    candidate_a_rank: int  # Rank in similarity order (0 = most similar)
    candidate_b_id: str
    candidate_b_index: int
    candidate_b_rank: int
    pair_type: str  # "neighbor" or "hard_negative"

    @property
    def pair_id(self) -> str:
        """Unique ID for this comparison pair."""
        return f"{self.job_id}:{self.candidate_a_id}:{self.candidate_b_id}"

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "job_id": self.job_id,
            "job_index": self.job_index,
            "candidate_a_id": self.candidate_a_id,
            "candidate_a_index": self.candidate_a_index,
            "candidate_a_rank": self.candidate_a_rank,
            "candidate_b_id": self.candidate_b_id,
            "candidate_b_index": self.candidate_b_index,
            "candidate_b_rank": self.candidate_b_rank,
            "pair_type": self.pair_type,
        }


class SparsePairSampler:
    """Efficient pair sampling strategy for LLM-based comparison.

    Instead of comparing all pairs (O(K^2)), we sample:
    - Neighbor comparisons: Compare with similar candidates by rank
    - Hard negative comparisons: Compare top candidates with potentially confusing ones
    """

    def __init__(
        self,
        neighbor_count: int = 8,
        hard_negative_count: int = 3,
        hard_negative_top_k: int = 20,
        seed: int | None = None,
    ) -> None:
        """Initialize sampler.

        Args:
            neighbor_count: Number of neighbor comparisons per candidate.
            hard_negative_count: Number of hard negative comparisons per top candidate.
            hard_negative_top_k: Top-K range for hard negative sampling.
            seed: Random seed for reproducibility.
        """
        self.neighbor_count = neighbor_count
        self.hard_negative_count = hard_negative_count
        self.hard_negative_top_k = hard_negative_top_k

        if seed is not None:
            random.seed(seed)

    def sample_pairs_for_job(
        self,
        job_id: str,
        job_index: int,
        candidates: list[tuple[str, int, float]],  # (cv_id, cv_index, score) sorted desc
    ) -> list[ComparisonPair]:
        """Sample pairs for pairwise comparison.

        Args:
            job_id: Job ID.
            job_index: Job index.
            candidates: List of (cv_id, cv_index, sim_score) sorted by similarity descending.

        Returns:
            List of ComparisonPair objects.
        """
        pairs = []
        n = len(candidates)

        if n < 2:
            return pairs

        # 1. Neighbor comparisons: Compare adjacent candidates in ranking
        # For each candidate, compare with next neighbor_count candidates
        for i in range(n - 1):
            cv_a_id, cv_a_idx, _ = candidates[i]

            for j in range(i + 1, min(i + 1 + self.neighbor_count, n)):
                cv_b_id, cv_b_idx, _ = candidates[j]

                pairs.append(
                    ComparisonPair(
                        job_id=job_id,
                        job_index=job_index,
                        candidate_a_id=cv_a_id,
                        candidate_a_index=cv_a_idx,
                        candidate_a_rank=i,
                        candidate_b_id=cv_b_id,
                        candidate_b_index=cv_b_idx,
                        candidate_b_rank=j,
                        pair_type="neighbor",
                    )
                )

        # 2. Hard negative comparisons: Top candidates vs slightly lower ones
        # These are informative for learning ranking boundaries
        top_k = min(self.hard_negative_top_k, n)

        for i in range(min(10, top_k)):  # Top 10 candidates
            cv_a_id, cv_a_idx, _ = candidates[i]

            # Sample hard negatives from positions 10-20 (or similar range)
            hard_neg_range = list(range(max(i + 1, top_k // 2), top_k))

            if not hard_neg_range:
                continue

            sampled = random.sample(
                hard_neg_range, min(self.hard_negative_count, len(hard_neg_range))
            )

            for j in sampled:
                cv_b_id, cv_b_idx, _ = candidates[j]

                pairs.append(
                    ComparisonPair(
                        job_id=job_id,
                        job_index=job_index,
                        candidate_a_id=cv_a_id,
                        candidate_a_index=cv_a_idx,
                        candidate_a_rank=i,
                        candidate_b_id=cv_b_id,
                        candidate_b_index=cv_b_idx,
                        candidate_b_rank=j,
                        pair_type="hard_negative",
                    )
                )

        # Remove duplicates (keep first occurrence)
        seen = set()
        unique_pairs = []
        for pair in pairs:
            # Normalize pair order to avoid (A, B) and (B, A) duplicates
            pair_key = tuple(sorted([pair.candidate_a_id, pair.candidate_b_id]))
            full_key = (pair.job_id, pair_key)

            if full_key not in seen:
                seen.add(full_key)
                unique_pairs.append(pair)

        logger.debug(
            f"Job {job_id}: Sampled {len(unique_pairs)} pairs from {n} candidates"
        )

        return unique_pairs

    def estimate_total_comparisons(
        self,
        n_jds: int,
        avg_candidates_per_jd: int,
    ) -> int:
        """Estimate total LLM API calls needed.

        Args:
            n_jds: Number of job descriptions.
            avg_candidates_per_jd: Average candidates per JD.

        Returns:
            Estimated number of comparisons.
        """
        # Neighbor pairs: Each candidate vs neighbor_count neighbors
        # Roughly: n * neighbor_count / 2 (to avoid double counting)
        neighbor_pairs = avg_candidates_per_jd * self.neighbor_count // 2

        # Hard negative pairs: Top 10 * hard_negative_count
        hard_negative_pairs = 10 * self.hard_negative_count

        pairs_per_jd = neighbor_pairs + hard_negative_pairs

        total = n_jds * pairs_per_jd

        logger.info(
            f"Estimated comparisons: {n_jds} JDs x ~{pairs_per_jd} pairs = {total:,} LLM calls"
        )

        return total
