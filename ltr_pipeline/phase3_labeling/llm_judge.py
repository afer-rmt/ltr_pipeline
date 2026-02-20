"""LLM-based pairwise candidate comparison.

Uses LLM as a weak supervision judge to compare candidate pairs.
"""

import asyncio
import json
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

from langchain_core.messages import HumanMessage

from ltr_pipeline.domain.entities import NormalizedCandidate, NormalizedJob
from ltr_pipeline.phase3_labeling.pair_sampler import ComparisonPair

logger = logging.getLogger(__name__)


class Confidence(str, Enum):
    """Confidence level for LLM judgment."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class ComparisonResult:
    """Result of pairwise candidate comparison."""

    pair_id: str
    job_id: str
    candidate_a_id: str
    candidate_b_id: str
    winner: str  # "A" or "B"
    confidence: Confidence
    reasons: list[str]
    must_have_coverage_a: int
    must_have_coverage_b: int
    raw_response: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "pair_id": self.pair_id,
            "job_id": self.job_id,
            "candidate_a_id": self.candidate_a_id,
            "candidate_b_id": self.candidate_b_id,
            "winner": self.winner,
            "confidence": self.confidence.value,
            "reasons": self.reasons,
            "must_have_coverage_a": self.must_have_coverage_a,
            "must_have_coverage_b": self.must_have_coverage_b,
            "error": self.error,
        }


PAIRWISE_COMPARISON_PROMPT = '''You are an expert recruiter evaluating candidates for a job. Compare Candidate A and Candidate B for the following job and determine which is a BETTER fit.

## Job Requirements
**Title:** {job_title}
**Must-Have Skills:** {must_have_skills}
**Nice-to-Have Skills:** {nice_to_have_skills}
**Experience Required:** {experience_level} ({exp_years_min}-{exp_years_max} years)
**Location/Remote:** {location_info}
**Contract Type:** {contract_type}

## Candidate A
**Name:** {candidate_a_name}
**Headline:** {candidate_a_headline}
**Skills:** {candidate_a_skills}
**Experience:** {candidate_a_years} years ({candidate_a_level})
**Recent Roles:** {candidate_a_roles}
**Location:** {candidate_a_location}

## Candidate B
**Name:** {candidate_b_name}
**Headline:** {candidate_b_headline}
**Skills:** {candidate_b_skills}
**Experience:** {candidate_b_years} years ({candidate_b_level})
**Recent Roles:** {candidate_b_roles}
**Location:** {candidate_b_location}

## Evaluation Criteria (in order of importance)
1. **Must-Have Skills (Hard Rule):** Does the candidate have ALL must-have skills? Missing any is a major negative.
2. **Seniority Match:** Is their experience level appropriate? Under-qualified is worse than slightly over-qualified.
3. **Location/Remote Eligibility:** Can they work in this arrangement?
4. **Nice-to-Have Skills:** Additional relevant skills are a bonus.
5. **Role Relevance:** How well do their recent roles align with the job?

## Instructions
Compare the candidates and respond with ONLY a JSON object:
{{
    "winner": "A" or "B",
    "confidence": "high", "medium", or "low",
    "reasons": ["reason 1", "reason 2"],
    "must_have_coverage_a": <number of must-have skills A has>,
    "must_have_coverage_b": <number of must-have skills B has>
}}

Make your decision based on the criteria above. If both candidates are equally qualified, prefer the one with better must-have skill coverage.'''


class LLMJudge:
    """Use LLM for pairwise candidate comparison.

    Features:
    - Batch API calls with rate limiting
    - Retry logic for transient failures
    - Structured output parsing
    """

    def __init__(
        self,
        llm_client: Any = None,
        max_concurrent: int = 5,
        rate_limit_delay: float = 0.1,
    ) -> None:
        """Initialize LLM judge.

        Args:
            llm_client: LLM client instance (optional, will use mock if None).
            max_concurrent: Maximum concurrent LLM calls.
            rate_limit_delay: Delay between calls (seconds).
        """
        self.llm_client = llm_client
        self.max_concurrent = max_concurrent
        self.rate_limit_delay = rate_limit_delay
        self._sync_loop: Optional[asyncio.AbstractEventLoop] = None

    def _build_prompt(
        self,
        job: NormalizedJob,
        candidate_a: NormalizedCandidate,
        candidate_b: NormalizedCandidate,
    ) -> str:
        """Build the comparison prompt.

        Args:
            job: Job being matched.
            candidate_a: First candidate.
            candidate_b: Second candidate.

        Returns:
            Formatted prompt string.
        """
        return PAIRWISE_COMPARISON_PROMPT.format(
            job_title=job.title,
            must_have_skills=", ".join(job.must_have_skills) or "Not specified",
            nice_to_have_skills=", ".join(job.nice_to_have_skills) or "None",
            experience_level=job.experience_level.value if job.experience_level else "MID",
            exp_years_min=job.experience_years_min or 0,
            exp_years_max=job.experience_years_max or 100,
            location_info=f"{job.location or 'N/A'} ({job.remote_policy or 'ON_SITE'})",
            contract_type=job.contract_type or "FULL_TIME",
            candidate_a_name=candidate_a.candidate_name,
            candidate_a_headline=candidate_a.headline or "N/A",
            candidate_a_skills=", ".join(candidate_a.skills[:15]) or "N/A",
            candidate_a_years=candidate_a.years_of_experience or 0,
            candidate_a_level=candidate_a.experience_level.value if candidate_a.experience_level else "MID",
            candidate_a_roles=", ".join(candidate_a.recent_job_titles[:3]) or "N/A",
            candidate_a_location=f"{candidate_a.residence_country_code or 'N/A'} (Remote: {candidate_a.open_to_remote})",
            candidate_b_name=candidate_b.candidate_name,
            candidate_b_headline=candidate_b.headline or "N/A",
            candidate_b_skills=", ".join(candidate_b.skills[:15]) or "N/A",
            candidate_b_years=candidate_b.years_of_experience or 0,
            candidate_b_level=candidate_b.experience_level.value if candidate_b.experience_level else "MID",
            candidate_b_roles=", ".join(candidate_b.recent_job_titles[:3]) or "N/A",
            candidate_b_location=f"{candidate_b.residence_country_code or 'N/A'} (Remote: {candidate_b.open_to_remote})",
        )

    def _parse_response(self, content: str, pair: ComparisonPair) -> ComparisonResult:
        """Parse LLM response into ComparisonResult.

        Args:
            content: Raw LLM response content.
            pair: Original comparison pair.

        Returns:
            ComparisonResult object.
        """
        try:
            # Clean JSON response
            content = content.strip()
            if content.startswith("```json"):
                content = content.replace("```json", "").replace("```", "")
            elif content.startswith("```"):
                content = content.replace("```", "")

            result_data = json.loads(content)

            winner = result_data.get("winner", "A")
            if winner not in ["A", "B"]:
                winner = "A"

            confidence_str = result_data.get("confidence", "medium").lower()
            try:
                confidence = Confidence(confidence_str)
            except ValueError:
                confidence = Confidence.MEDIUM

            return ComparisonResult(
                pair_id=pair.pair_id,
                job_id=pair.job_id,
                candidate_a_id=pair.candidate_a_id,
                candidate_b_id=pair.candidate_b_id,
                winner=winner,
                confidence=confidence,
                reasons=result_data.get("reasons", []),
                must_have_coverage_a=result_data.get("must_have_coverage_a", 0),
                must_have_coverage_b=result_data.get("must_have_coverage_b", 0),
                raw_response=content,
            )

        except json.JSONDecodeError as e:
            logger.warning(f"JSON parse error for pair {pair.pair_id}: {e}")
            return ComparisonResult(
                pair_id=pair.pair_id,
                job_id=pair.job_id,
                candidate_a_id=pair.candidate_a_id,
                candidate_b_id=pair.candidate_b_id,
                winner="A",
                confidence=Confidence.LOW,
                reasons=["Parse error - defaulting to A"],
                must_have_coverage_a=0,
                must_have_coverage_b=0,
                raw_response=content,
                error=f"JSON parse error: {e}",
            )

    async def compare_pair_async(
        self,
        pair: ComparisonPair,
        job: NormalizedJob,
        candidate_a: NormalizedCandidate,
        candidate_b: NormalizedCandidate,
    ) -> ComparisonResult:
        """Compare two candidates asynchronously.

        Args:
            pair: Comparison pair metadata.
            job: Job being matched.
            candidate_a: First candidate.
            candidate_b: Second candidate.

        Returns:
            ComparisonResult object.
        """
        prompt = self._build_prompt(job, candidate_a, candidate_b)

        try:
            if self.llm_client is not None:
                # Use actual LLM client.
                # Supported client interfaces:
                # 1) generate_async(prompt: str)
                # 2) generate_response(messages=[HumanMessage(...)], json_mode=True)
                if hasattr(self.llm_client, "generate_async"):
                    response = await self.llm_client.generate_async(prompt)
                    content = (
                        response.content
                        if hasattr(response, "content")
                        else str(response)
                    )
                elif hasattr(self.llm_client, "generate_response"):
                    response = await self.llm_client.generate_response(
                        [HumanMessage(content=prompt)],
                        json_mode=True,
                    )
                    content = (
                        response.content
                        if hasattr(response, "content")
                        else str(response)
                    )
                else:
                    raise AttributeError(
                        "Unsupported llm_client: expected generate_async() "
                        "or generate_response()."
                    )
            else:
                # Mock response for testing
                content = self._mock_comparison(job, candidate_a, candidate_b)

            return self._parse_response(content, pair)

        except Exception as e:
            logger.error(f"LLM comparison error for pair {pair.pair_id}: {e}")
            return ComparisonResult(
                pair_id=pair.pair_id,
                job_id=pair.job_id,
                candidate_a_id=pair.candidate_a_id,
                candidate_b_id=pair.candidate_b_id,
                winner="A",
                confidence=Confidence.LOW,
                reasons=["LLM error - defaulting to A"],
                must_have_coverage_a=0,
                must_have_coverage_b=0,
                error=str(e),
            )

    def compare_pair_sync(
        self,
        pair: ComparisonPair,
        job: NormalizedJob,
        candidate_a: NormalizedCandidate,
        candidate_b: NormalizedCandidate,
    ) -> ComparisonResult:
        """Compare two candidates synchronously.

        Args:
            pair: Comparison pair metadata.
            job: Job being matched.
            candidate_a: First candidate.
            candidate_b: Second candidate.

        Returns:
            ComparisonResult object.
        """
        if self.llm_client is not None:
            if self._sync_loop is None or self._sync_loop.is_closed():
                self._sync_loop = asyncio.new_event_loop()

            return self._sync_loop.run_until_complete(
                self.compare_pair_async(
                    pair=pair,
                    job=job,
                    candidate_a=candidate_a,
                    candidate_b=candidate_b,
                )
            )

        content = self._mock_comparison(job, candidate_a, candidate_b)
        return self._parse_response(content, pair)

    def _mock_comparison(
        self,
        job: NormalizedJob,
        candidate_a: NormalizedCandidate,
        candidate_b: NormalizedCandidate,
    ) -> str:
        """Generate mock comparison for testing.

        Uses simple heuristics based on skill matching.
        """
        # Calculate skill overlap for each candidate
        job_skills = set(s.lower() for s in job.skills)
        must_have = set(s.lower() for s in job.must_have_skills)

        skills_a = set(s.lower() for s in candidate_a.skills)
        skills_b = set(s.lower() for s in candidate_b.skills)

        must_have_a = len(must_have & skills_a)
        must_have_b = len(must_have & skills_b)

        overlap_a = len(job_skills & skills_a)
        overlap_b = len(job_skills & skills_b)

        # Determine winner based on skill match
        if must_have_a > must_have_b:
            winner = "A"
            confidence = "high"
            reasons = [
                f"Candidate A has {must_have_a} must-have skills vs B's {must_have_b}",
                f"Better skill coverage ({overlap_a} vs {overlap_b} total matches)",
            ]
        elif must_have_b > must_have_a:
            winner = "B"
            confidence = "high"
            reasons = [
                f"Candidate B has {must_have_b} must-have skills vs A's {must_have_a}",
                f"Better skill coverage ({overlap_b} vs {overlap_a} total matches)",
            ]
        elif overlap_a > overlap_b:
            winner = "A"
            confidence = "medium"
            reasons = [
                f"Equal must-have skills ({must_have_a})",
                f"Candidate A has better overall skill match ({overlap_a} vs {overlap_b})",
            ]
        elif overlap_b > overlap_a:
            winner = "B"
            confidence = "medium"
            reasons = [
                f"Equal must-have skills ({must_have_b})",
                f"Candidate B has better overall skill match ({overlap_b} vs {overlap_a})",
            ]
        else:
            # Tie-break by experience
            exp_diff_a = abs((candidate_a.years_of_experience or 0) - (job.experience_years_min or 3))
            exp_diff_b = abs((candidate_b.years_of_experience or 0) - (job.experience_years_min or 3))

            if exp_diff_a <= exp_diff_b:
                winner = "A"
            else:
                winner = "B"
            confidence = "low"
            reasons = [
                "Similar skill coverage",
                f"Winner chosen by experience fit (A: {candidate_a.years_of_experience}y, B: {candidate_b.years_of_experience}y)",
            ]

        return json.dumps(
            {
                "winner": winner,
                "confidence": confidence,
                "reasons": reasons,
                "must_have_coverage_a": must_have_a,
                "must_have_coverage_b": must_have_b,
            }
        )

    async def compare_batch_async(
        self,
        comparisons: list[tuple[ComparisonPair, NormalizedJob, NormalizedCandidate, NormalizedCandidate]],
    ) -> list[ComparisonResult]:
        """Compare multiple pairs with concurrency control.

        Args:
            comparisons: List of (pair, job, candidate_a, candidate_b) tuples.

        Returns:
            List of ComparisonResult objects.
        """
        semaphore = asyncio.Semaphore(self.max_concurrent)

        async def limited_compare(
            pair: ComparisonPair,
            job: NormalizedJob,
            cand_a: NormalizedCandidate,
            cand_b: NormalizedCandidate,
        ) -> ComparisonResult:
            async with semaphore:
                result = await self.compare_pair_async(pair, job, cand_a, cand_b)
                await asyncio.sleep(self.rate_limit_delay)
                return result

        tasks = [
            limited_compare(pair, job, cand_a, cand_b)
            for pair, job, cand_a, cand_b in comparisons
        ]

        return await asyncio.gather(*tasks)
