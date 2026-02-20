"""Candidate selector for building JD → CV mappings.

Creates the final mapping used by Phase 3 for pairwise comparison.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ltr_pipeline.domain.entities import NormalizedCandidate, NormalizedJob

logger = logging.getLogger(__name__)


@dataclass
class CandidateSelection:
    """Selection of candidates for a job."""

    job_id: str
    job_index: int
    candidates: list[tuple[str, int, float]] = field(default_factory=list)
    # List of (cv_id, cv_index, similarity_score)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "job_id": self.job_id,
            "job_index": self.job_index,
            "candidates": [
                {"cv_id": cv_id, "cv_index": cv_idx, "similarity": score}
                for cv_id, cv_idx, score in self.candidates
            ],
            "num_candidates": len(self.candidates),
        }


class CandidateSelector:
    """Build and manage JD → CV mappings."""

    def __init__(
        self,
        jobs: list[NormalizedJob],
        candidates: list[NormalizedCandidate],
    ) -> None:
        """Initialize selector.

        Args:
            jobs: List of normalized jobs.
            candidates: List of normalized candidates.
        """
        self.jobs = jobs
        self.candidates = candidates

        # Build index mappings
        self.job_id_to_index = {job.id: i for i, job in enumerate(jobs)}
        self.cv_id_to_index = {cv.id: i for i, cv in enumerate(candidates)}

    def build_selections(
        self,
        jd_to_cvs_indices: dict[int, list[tuple[int, float]]],
    ) -> list[CandidateSelection]:
        """Build candidate selections from similarity results.

        Args:
            jd_to_cvs_indices: Dict mapping jd_index -> [(cv_index, score), ...].

        Returns:
            List of CandidateSelection objects.
        """
        selections = []

        for jd_idx, cv_scores in jd_to_cvs_indices.items():
            job = self.jobs[jd_idx]

            candidates_list = [
                (self.candidates[cv_idx].id, cv_idx, score) for cv_idx, score in cv_scores
            ]

            selection = CandidateSelection(
                job_id=job.id,
                job_index=jd_idx,
                candidates=candidates_list,
            )
            selections.append(selection)

        logger.info(f"Built {len(selections)} candidate selections")

        return selections

    def save_mapping(
        self,
        selections: list[CandidateSelection],
        output_path: Path,
    ) -> None:
        """Save JD → CV mapping to JSON file.

        Args:
            selections: List of candidate selections.
            output_path: Path to save JSON file.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "metadata": {
                "num_jobs": len(self.jobs),
                "num_candidates": len(self.candidates),
                "num_selections": len(selections),
            },
            "selections": [s.to_dict() for s in selections],
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        logger.info(f"Saved JD→CV mapping to {output_path}")

    @classmethod
    def load_mapping(cls, mapping_path: Path) -> dict[str, Any]:
        """Load JD → CV mapping from JSON file.

        Args:
            mapping_path: Path to JSON file.

        Returns:
            Mapping data dictionary.
        """
        with open(mapping_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def get_top_candidates_for_job(
        self,
        job_id: str,
        selections: list[CandidateSelection],
        top_k: int | None = None,
    ) -> list[tuple[NormalizedCandidate, float]]:
        """Get top candidates for a specific job.

        Args:
            job_id: Job ID.
            selections: List of candidate selections.
            top_k: Optional limit on number of candidates.

        Returns:
            List of (candidate, similarity_score) tuples.
        """
        for selection in selections:
            if selection.job_id == job_id:
                results = []
                candidates_to_return = selection.candidates[:top_k] if top_k else selection.candidates
                for cv_id, cv_idx, score in candidates_to_return:
                    results.append((self.candidates[cv_idx], score))
                return results

        return []

    def get_statistics(
        self,
        selections: list[CandidateSelection],
    ) -> dict[str, Any]:
        """Calculate statistics about the selections.

        Args:
            selections: List of candidate selections.

        Returns:
            Statistics dictionary.
        """
        if not selections:
            return {}

        num_candidates_per_job = [len(s.candidates) for s in selections]
        all_scores = [
            score for s in selections for _, _, score in s.candidates
        ]

        return {
            "total_jobs": len(selections),
            "total_candidates": len(self.candidates),
            "total_pairs": sum(num_candidates_per_job),
            "avg_candidates_per_job": sum(num_candidates_per_job) / len(selections),
            "min_candidates_per_job": min(num_candidates_per_job),
            "max_candidates_per_job": max(num_candidates_per_job),
            "avg_similarity_score": sum(all_scores) / len(all_scores) if all_scores else 0,
            "min_similarity_score": min(all_scores) if all_scores else 0,
            "max_similarity_score": max(all_scores) if all_scores else 0,
        }
