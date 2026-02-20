"""Score accumulator for pairwise comparison results.

Accumulates wins/losses into candidate scores per job.
"""

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from ltr_pipeline.phase3_labeling.llm_judge import ComparisonResult, Confidence

logger = logging.getLogger(__name__)

# Confidence weights
CONFIDENCE_WEIGHTS = {
    Confidence.HIGH: 1.0,
    Confidence.MEDIUM: 0.5,
    Confidence.LOW: 0.25,
}


@dataclass
class CandidateScore:
    """Accumulated score for a candidate within a job."""

    candidate_id: str
    wins: int = 0
    losses: int = 0
    score: float = 0.0
    comparisons: int = 0
    high_confidence_wins: int = 0
    low_confidence_losses: int = 0

    @property
    def win_rate(self) -> float:
        """Calculate win rate."""
        if self.comparisons == 0:
            return 0.5
        return self.wins / self.comparisons

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "candidate_id": self.candidate_id,
            "wins": self.wins,
            "losses": self.losses,
            "score": self.score,
            "comparisons": self.comparisons,
            "win_rate": self.win_rate,
            "high_confidence_wins": self.high_confidence_wins,
            "low_confidence_losses": self.low_confidence_losses,
        }


class ScoreAccumulator:
    """Accumulate pairwise comparison results into candidate scores.

    Strategy:
    - Winner gets +w, loser gets -w (w = confidence weight)
    - Tracks win/loss counts for analysis
    """

    def __init__(
        self,
        weight_high: float = 1.0,
        weight_medium: float = 0.5,
        weight_low: float = 0.25,
    ) -> None:
        """Initialize accumulator.

        Args:
            weight_high: Weight for high confidence comparisons.
            weight_medium: Weight for medium confidence comparisons.
            weight_low: Weight for low confidence comparisons.
        """
        self.weights = {
            Confidence.HIGH: weight_high,
            Confidence.MEDIUM: weight_medium,
            Confidence.LOW: weight_low,
        }

        # job_id -> candidate_id -> CandidateScore
        self.scores: dict[str, dict[str, CandidateScore]] = defaultdict(dict)

    def add_comparison(self, result: ComparisonResult) -> None:
        """Add a comparison result and update scores.

        Args:
            result: Comparison result from LLM judge.
        """
        if result.error:
            logger.debug(f"Skipping comparison with error: {result.pair_id}")
            return

        job_id = result.job_id
        candidate_a_id = result.candidate_a_id
        candidate_b_id = result.candidate_b_id

        weight = self.weights.get(result.confidence, 0.5)

        # Determine winner and loser
        if result.winner == "A":
            winner_id = candidate_a_id
            loser_id = candidate_b_id
        else:
            winner_id = candidate_b_id
            loser_id = candidate_a_id

        # Initialize scores if needed
        for cid in [candidate_a_id, candidate_b_id]:
            if cid not in self.scores[job_id]:
                self.scores[job_id][cid] = CandidateScore(candidate_id=cid)

        # Update winner
        winner_score = self.scores[job_id][winner_id]
        winner_score.wins += 1
        winner_score.score += weight
        winner_score.comparisons += 1
        if result.confidence == Confidence.HIGH:
            winner_score.high_confidence_wins += 1

        # Update loser
        loser_score = self.scores[job_id][loser_id]
        loser_score.losses += 1
        loser_score.score -= weight
        loser_score.comparisons += 1
        if result.confidence == Confidence.LOW:
            loser_score.low_confidence_losses += 1

    def add_comparisons(self, results: list[ComparisonResult]) -> None:
        """Add multiple comparison results.

        Args:
            results: List of comparison results.
        """
        for result in results:
            self.add_comparison(result)

    def get_job_rankings(self, job_id: str) -> list[CandidateScore]:
        """Get candidates ranked by score for a job.

        Args:
            job_id: Job ID.

        Returns:
            List of CandidateScore objects sorted by score descending.
        """
        if job_id not in self.scores:
            return []

        candidates = list(self.scores[job_id].values())
        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates

    def get_all_rankings(self) -> dict[str, list[CandidateScore]]:
        """Get rankings for all jobs.

        Returns:
            Dict mapping job_id -> sorted list of CandidateScore.
        """
        return {job_id: self.get_job_rankings(job_id) for job_id in self.scores}

    def get_statistics(self) -> dict[str, Any]:
        """Calculate overall statistics.

        Returns:
            Statistics dictionary.
        """
        all_scores = []
        all_win_rates = []
        total_comparisons = 0

        for job_id, candidates in self.scores.items():
            for candidate in candidates.values():
                all_scores.append(candidate.score)
                all_win_rates.append(candidate.win_rate)
                total_comparisons += candidate.comparisons

        # Each comparison is counted twice (once for each candidate)
        total_comparisons = total_comparisons // 2

        return {
            "num_jobs": len(self.scores),
            "num_candidates_total": sum(len(c) for c in self.scores.values()),
            "total_comparisons": total_comparisons,
            "avg_score": sum(all_scores) / len(all_scores) if all_scores else 0,
            "min_score": min(all_scores) if all_scores else 0,
            "max_score": max(all_scores) if all_scores else 0,
            "avg_win_rate": sum(all_win_rates) / len(all_win_rates) if all_win_rates else 0,
        }

    def to_dict(self) -> dict[str, Any]:
        """Convert all scores to dictionary.

        Returns:
            Dict mapping job_id -> list of candidate score dicts.
        """
        return {
            job_id: [c.to_dict() for c in self.get_job_rankings(job_id)]
            for job_id in self.scores
        }
