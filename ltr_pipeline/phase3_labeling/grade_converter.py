"""Grade converter for LTR labels.

Converts accumulated scores to grades (0-3) using percentile-based thresholds.
"""

import logging
from typing import Any

from ltr_pipeline.phase3_labeling.score_accumulator import CandidateScore

logger = logging.getLogger(__name__)


class GradeConverter:
    """Convert accumulated scores to LTR grades.

    Uses percentile-based grading relative to each job's candidate pool:
    - Top 5% → Grade 3 (Excellent)
    - Next 15% → Grade 2 (Good)
    - Next 30% → Grade 1 (Average)
    - Rest → Grade 0 (Poor)
    """

    def __init__(
        self,
        grade_3_percentile: float = 0.95,
        grade_2_percentile: float = 0.80,
        grade_1_percentile: float = 0.50,
    ) -> None:
        """Initialize converter.

        Args:
            grade_3_percentile: Percentile threshold for grade 3 (top X%).
            grade_2_percentile: Percentile threshold for grade 2.
            grade_1_percentile: Percentile threshold for grade 1.
        """
        self.thresholds = [
            (grade_3_percentile, 3),
            (grade_2_percentile, 2),
            (grade_1_percentile, 1),
            (0.0, 0),
        ]

    def convert_to_grades(
        self,
        rankings: list[CandidateScore],
    ) -> dict[str, int]:
        """Convert ranked candidates to grades (0-3).

        Args:
            rankings: Candidates sorted by score descending.

        Returns:
            Dict mapping candidate_id -> grade.
        """
        n = len(rankings)
        if n == 0:
            return {}

        grades = {}

        for i, candidate in enumerate(rankings):
            # Calculate percentile (0 = worst, 1 = best)
            # Position 0 = top, so percentile = 1 - (i / n)
            percentile = 1.0 - (i / n)

            # Assign grade based on percentile
            grade = 0
            for threshold, g in self.thresholds:
                if percentile >= threshold:
                    grade = g
                    break

            grades[candidate.candidate_id] = grade

        return grades

    def convert_all_jobs(
        self,
        all_rankings: dict[str, list[CandidateScore]],
    ) -> dict[str, dict[str, int]]:
        """Convert grades for all jobs.

        Args:
            all_rankings: Dict mapping job_id -> sorted list of CandidateScore.

        Returns:
            Dict mapping job_id -> {candidate_id -> grade}.
        """
        result = {}

        for job_id, rankings in all_rankings.items():
            result[job_id] = self.convert_to_grades(rankings)

        # Log grade distribution
        all_grades = [
            g for job_grades in result.values() for g in job_grades.values()
        ]

        if all_grades:
            grade_counts = {i: all_grades.count(i) for i in range(4)}
            total = len(all_grades)
            logger.info(
                f"Grade distribution: "
                f"G0={grade_counts[0]/total:.1%}, "
                f"G1={grade_counts[1]/total:.1%}, "
                f"G2={grade_counts[2]/total:.1%}, "
                f"G3={grade_counts[3]/total:.1%}"
            )

        return result

    def get_grade_statistics(
        self,
        all_grades: dict[str, dict[str, int]],
    ) -> dict[str, Any]:
        """Calculate grade statistics.

        Args:
            all_grades: Dict mapping job_id -> {candidate_id -> grade}.

        Returns:
            Statistics dictionary.
        """
        grades_flat = [
            g for job_grades in all_grades.values() for g in job_grades.values()
        ]

        if not grades_flat:
            return {}

        total = len(grades_flat)
        grade_counts = {i: grades_flat.count(i) for i in range(4)}

        return {
            "total_labels": total,
            "grade_0_count": grade_counts[0],
            "grade_1_count": grade_counts[1],
            "grade_2_count": grade_counts[2],
            "grade_3_count": grade_counts[3],
            "grade_0_pct": grade_counts[0] / total,
            "grade_1_pct": grade_counts[1] / total,
            "grade_2_pct": grade_counts[2] / total,
            "grade_3_pct": grade_counts[3] / total,
            "avg_grade": sum(grades_flat) / total,
        }
