"""CV Dataset Validator.

Validates CV records from the raw_cvs_json.jsonl format.
"""

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class CVParseResult:
    """Result of parsing a single CV."""

    candidate_name: str = ""
    headline: str = ""
    location: dict[str, Any] = field(default_factory=dict)
    skills: dict[str, list[str]] = field(default_factory=dict)
    education: list[dict[str, Any]] = field(default_factory=list)
    experience: list[dict[str, Any]] = field(default_factory=list)
    certifications: list[Any] = field(default_factory=list)
    description: dict[str, Any] = field(default_factory=dict)
    role_classification: dict[str, Any] = field(default_factory=dict)
    source_id: str = ""
    is_valid: bool = False
    validation_errors: list[str] = field(default_factory=list)
    record_index: int = 0

    @property
    def total_skills_count(self) -> int:
        """Count total skills across all categories."""
        if isinstance(self.skills, dict):
            return sum(len(v) for v in self.skills.values() if isinstance(v, list))
        elif isinstance(self.skills, list):
            return len(self.skills)
        return 0


class CVValidator:
    """Validates CV dataset from raw_cvs_json.jsonl format."""

    REQUIRED_FIELDS = ["candidateName"]
    RECOMMENDED_FIELDS = ["skills", "experience", "education"]

    def __init__(self, min_skills: int = 3) -> None:
        """Initialize validator.

        Args:
            min_skills: Minimum skills required for a valid CV.
        """
        self.min_skills = min_skills
        self.stats = {
            "total": 0,
            "valid": 0,
            "invalid": 0,
            "missing_name": 0,
            "missing_skills": 0,
            "missing_experience": 0,
            "missing_education": 0,
            "parse_errors": 0,
        }

    def parse_record(self, record: dict[str, Any], index: int = 0) -> CVParseResult:
        """Parse a single CV record.

        Args:
            record: CV record dictionary.
            index: Record index for error reporting.

        Returns:
            CVParseResult with parsed data.
        """
        result = CVParseResult(record_index=index)
        self.stats["total"] += 1

        try:
            # Preserve original candidate ID when available (Vespa doc ID / document_id)
            result.source_id = (
                record.get("document_id")
                or record.get("documentId")
                or record.get("id")
                or record.get("metadata", {}).get("document_id", "")
                or record.get("vespa_document", {}).get("id", "")
            )

            # Core identity
            result.candidate_name = record.get("candidateName", "")
            result.headline = record.get("headline", "")

            # Location
            result.location = record.get("location", {}) or {}

            # Skills (can be dict or list)
            skills_data = record.get("skills", {})
            if isinstance(skills_data, dict):
                result.skills = skills_data
            elif isinstance(skills_data, list):
                result.skills = {"TECHNICAL": skills_data}
            else:
                result.skills = {}

            # Experience
            result.experience = record.get("experience", []) or []

            # Education
            result.education = record.get("education", []) or []

            # Certifications
            result.certifications = record.get("certifications", []) or []

            # Description/Summary
            result.description = record.get("description", {}) or {}

            # Role classification
            result.role_classification = record.get("roleClassification", {}) or {}

        except Exception as e:
            result.validation_errors.append(f"Parse error: {e}")
            self.stats["parse_errors"] += 1
            logger.warning(f"CV parse error at index {index}: {e}")

        return result

    def validate(self, result: CVParseResult) -> bool:
        """Validate a parsed CV result.

        Args:
            result: Parsed CV result.

        Returns:
            True if valid, False otherwise.
        """
        errors = []

        # Required: candidate name
        if not result.candidate_name:
            errors.append("Missing candidate name")
            self.stats["missing_name"] += 1

        # Recommended: skills
        if result.total_skills_count < self.min_skills:
            self.stats["missing_skills"] += 1
            # Not a blocking error, just tracked

        # Recommended: experience
        if not result.experience:
            self.stats["missing_experience"] += 1

        # Recommended: education
        if not result.education:
            self.stats["missing_education"] += 1

        result.validation_errors.extend(errors)
        result.is_valid = "Missing candidate name" not in errors

        if result.is_valid:
            self.stats["valid"] += 1
        else:
            self.stats["invalid"] += 1

        return result.is_valid

    def get_field_coverage(self, results: list[CVParseResult]) -> dict[str, float]:
        """Calculate field coverage across all results.

        Args:
            results: List of parsed CV results.

        Returns:
            Dict mapping field name to coverage percentage.
        """
        if not results:
            return {}

        total = len(results)
        coverage = {
            "candidate_name": sum(1 for r in results if r.candidate_name) / total,
            "headline": sum(1 for r in results if r.headline) / total,
            "location": sum(1 for r in results if r.location) / total,
            "skills": sum(1 for r in results if r.total_skills_count > 0) / total,
            "experience": sum(1 for r in results if r.experience) / total,
            "education": sum(1 for r in results if r.education) / total,
            "certifications": sum(1 for r in results if r.certifications) / total,
            "description": sum(1 for r in results if r.description) / total,
            "role_classification": sum(1 for r in results if r.role_classification) / total,
        }

        return coverage

    def get_stats(self) -> dict[str, Any]:
        """Get validation statistics."""
        return self.stats.copy()
