"""Normalizers to convert raw JD/CV to Vespa-compatible format."""

import logging
import re
from typing import Any, Optional

from ltr_pipeline.config import (
    CONTRACT_PATTERNS,
    COUNTRY_CODE_TO_CONTINENT,
    EDUCATION_PATTERNS,
    EXPERIENCE_PATTERNS,
    LOCATION_TO_COUNTRY_CODE,
    REMOTE_PATTERNS,
)
from ltr_pipeline.domain.entities import (
    EducationLevel,
    ExperienceLevel,
    NormalizedCandidate,
    NormalizedJob,
)
from ltr_pipeline.phase1_validation.cv_validator import CVParseResult
from ltr_pipeline.phase1_validation.jd_validator import JDParseResult

logger = logging.getLogger(__name__)


def normalize_skills(skills: list[str]) -> list[str]:
    """Normalize and deduplicate skill list.

    Args:
        skills: Raw skill strings.

    Returns:
        Normalized, deduplicated skills.
    """
    normalized = []
    seen = set()

    for skill in skills:
        if not skill:
            continue

        # Clean whitespace
        skill_clean = skill.strip()

        # Normalize case
        skill_lower = skill_clean.lower()

        # Skip if already seen
        if skill_lower in seen:
            continue
        seen.add(skill_lower)

        # Keep acronyms uppercase (e.g., SQL, AWS, API)
        if skill_clean.isupper() and len(skill_clean) <= 6:
            normalized.append(skill_clean)
        else:
            # Title case for normal skills
            normalized.append(skill_clean.title())

    return normalized


def infer_country_code(location: str) -> Optional[str]:
    """Infer country code from location string.

    Args:
        location: Location string (e.g., "New York, USA").

    Returns:
        ISO country code or None.
    """
    if not location:
        return None

    location_lower = location.lower()

    for pattern, code in LOCATION_TO_COUNTRY_CODE.items():
        if pattern in location_lower:
            return code

    return None


def infer_continent(country_code: Optional[str]) -> Optional[str]:
    """Infer continent from country code.

    Args:
        country_code: ISO country code.

    Returns:
        Continent name or None.
    """
    if not country_code:
        return None

    return COUNTRY_CODE_TO_CONTINENT.get(country_code)


def infer_experience_level(text: str) -> tuple[Optional[ExperienceLevel], int, int]:
    """Infer experience level from text.

    Args:
        text: Job description or title text.

    Returns:
        Tuple of (level, min_years, max_years).
    """
    text_lower = text.lower()

    level_ranges = {
        ExperienceLevel.JUNIOR: (0, 2),
        ExperienceLevel.MID: (3, 5),
        ExperienceLevel.SENIOR: (6, 9),
        ExperienceLevel.STAFF: (10, 14),
        ExperienceLevel.PRINCIPAL: (15, 25),
    }

    for level, patterns in EXPERIENCE_PATTERNS.items():
        for pattern in patterns:
            if pattern in text_lower:
                exp_level = ExperienceLevel(level)
                min_y, max_y = level_ranges[exp_level]
                return exp_level, min_y, max_y

    # Try to extract explicit years
    years_match = re.search(r"(\d+)\s*[-+]?\s*(\d*)\s*years?", text_lower)
    if years_match:
        min_years = int(years_match.group(1))
        max_years = int(years_match.group(2)) if years_match.group(2) else min_years + 3

        # Derive level from years
        level = ExperienceLevel.from_years(min_years)
        return level, min_years, max_years

    # Default to MID
    return ExperienceLevel.MID, 3, 5


def infer_education_level(text: str) -> EducationLevel:
    """Infer education level from text.

    Args:
        text: Education title or requirement text.

    Returns:
        EducationLevel enum.
    """
    text_lower = text.lower()

    for level, patterns in EDUCATION_PATTERNS.items():
        for pattern in patterns:
            if pattern in text_lower:
                return EducationLevel(level)

    return EducationLevel.UNKNOWN


def infer_contract_type(text: str) -> str:
    """Infer contract type from text.

    Args:
        text: Contract type or job description text.

    Returns:
        Contract type string.
    """
    text_lower = text.lower()

    for contract_type, patterns in CONTRACT_PATTERNS.items():
        for pattern in patterns:
            if pattern in text_lower:
                return contract_type

    return "FULL_TIME"


def infer_remote_policy(text: str) -> str:
    """Infer remote work policy from text.

    Args:
        text: Job description or location text.

    Returns:
        Remote policy string.
    """
    text_lower = text.lower()

    for policy, patterns in REMOTE_PATTERNS.items():
        for pattern in patterns:
            if pattern in text_lower:
                return policy

    return "ON_SITE"


class JDNormalizer:
    """Normalize JD parse results to NormalizedJob entities."""

    def normalize(self, parse_result: JDParseResult) -> NormalizedJob:
        """Convert parsed JD to NormalizedJob.

        Args:
            parse_result: Parsed JD result.

        Returns:
            NormalizedJob entity.
        """
        # Generate ID
        jd_id = NormalizedJob.generate_id(
            parse_result.title, parse_result.raw_text[:500]
        )

        # Normalize skills
        skills = normalize_skills(parse_result.skills)

        # Split into must-have and nice-to-have (first 1/3 as must-have)
        split_idx = max(2, len(skills) // 3)
        must_have_skills = skills[:split_idx]
        nice_to_have_skills = skills[split_idx:]

        # Infer experience level
        combined_text = f"{parse_result.title} {parse_result.raw_text}"
        exp_level, exp_min, exp_max = infer_experience_level(combined_text)

        # Infer education level from requirements
        edu_level = EducationLevel.UNKNOWN
        if parse_result.skills:
            for skill in parse_result.skills:
                inferred = infer_education_level(skill)
                if inferred != EducationLevel.UNKNOWN:
                    edu_level = inferred
                    break

        # Infer location and country
        country_code = infer_country_code(parse_result.location)
        continent = infer_continent(country_code)

        # Infer contract type
        contract_type = infer_contract_type(parse_result.contract_type or combined_text)

        # Infer remote policy
        remote_policy = infer_remote_policy(combined_text)

        # Build responsibilities text
        responsibilities_text = " ".join(parse_result.responsibilities)

        # Build search text
        search_text = f"{parse_result.title} {' '.join(skills[:15])} {parse_result.raw_text[:500]}"

        return NormalizedJob(
            id=jd_id,
            title=parse_result.title,
            company_industry=parse_result.industry or None,
            job_description_plain=parse_result.raw_text.strip(),
            responsibilities_text=responsibilities_text or None,
            skills=skills,
            must_have_skills=must_have_skills,
            nice_to_have_skills=nice_to_have_skills,
            experience_level=exp_level,
            experience_years_min=exp_min,
            experience_years_max=exp_max,
            education_level=edu_level if edu_level != EducationLevel.UNKNOWN else None,
            location=parse_result.location or None,
            country_code=country_code,
            continent=continent,
            remote_policy=remote_policy,
            contract_type=contract_type,
            search_text=search_text,
            raw_html=None,  # Don't store large HTML
        )


class CVNormalizer:
    """Normalize CV parse results to NormalizedCandidate entities."""

    def normalize(self, parse_result: CVParseResult) -> NormalizedCandidate:
        """Convert parsed CV to NormalizedCandidate.

        Args:
            parse_result: Parsed CV result.

        Returns:
            NormalizedCandidate entity.
        """
        # Preserve source document ID (Vespa document_id) when available.
        cv_id = parse_result.source_id or NormalizedCandidate.generate_id(
            parse_result.candidate_name
        )

        # Flatten skills from categories
        skills: list[str] = []
        skills_by_category: dict[str, list[str]] = {}

        if isinstance(parse_result.skills, dict):
            for category in ["TECHNICAL", "MANAGEMENT", "SOFT"]:
                cat_skills = parse_result.skills.get(category, [])
                if cat_skills:
                    skills_by_category[category] = cat_skills
                    skills.extend(cat_skills)
        elif isinstance(parse_result.skills, list):
            skills = parse_result.skills
            skills_by_category = {"TECHNICAL": skills}

        skills = normalize_skills(skills)

        # Calculate years of experience
        years = self._calculate_years_of_experience(parse_result)

        # Derive experience level
        exp_level = ExperienceLevel.from_years(years)

        # Extract highest education level
        highest_edu = self._extract_highest_education(parse_result.education)
        education_fields = self._extract_education_fields(parse_result.education)

        # Location
        location = parse_result.location
        country_code = location.get("countryCode") if location else None
        country_name = location.get("country") if location else None
        continent = location.get("continent") if location else None

        if not continent and country_code:
            continent = infer_continent(country_code)

        # Preferences from experience
        open_to_remote, open_to_contract = self._extract_preferences(parse_result.experience)

        # Role classification
        role_class = parse_result.role_classification
        domain_tags = (
            [d.lower() for d in role_class.get("domainTags", []) if d]
            if role_class
            else []
        )
        primary_role_families = (
            [r.lower() for r in role_class.get("primaryRoleFamilies", []) if r]
            if role_class
            else []
        )
        top_strengths = (
            [s for s in role_class.get("topStrengths", [])[:5] if s]
            if role_class
            else []
        )

        # Recent job titles
        recent_titles = self._extract_recent_titles(parse_result.experience)

        # Summary
        description = parse_result.description
        summary = description.get("summary") if description else None

        # Current company
        current_company = self._extract_current_company(parse_result.experience)

        # Experience descriptions for semantic matching
        exp_descriptions = self._extract_experience_descriptions(parse_result.experience)

        # Build search text
        headline_text = parse_result.headline if parse_result.headline else ""
        summary_text = summary if summary else ""
        search_text = f"{parse_result.candidate_name} {headline_text} {summary_text} {' '.join(skills[:20])}"

        return NormalizedCandidate(
            id=cv_id,
            candidate_name=parse_result.candidate_name,
            headline=parse_result.headline or None,
            current_company=current_company,
            skills=skills,
            skills_by_category=skills_by_category,
            years_of_experience=years,
            experience_level=exp_level,
            experience_years_min=max(0, years - 2),
            experience_years_max=years + 3,
            highest_education_level=highest_edu,
            education_fields=education_fields,
            residence_country_code=country_code,
            residence_country_name=country_name,
            continent=continent,
            open_to_remote=open_to_remote,
            open_to_contract=open_to_contract,
            domain_tags=domain_tags,
            primary_role_families=primary_role_families,
            top_strengths=top_strengths,
            recent_job_titles=recent_titles,
            summary=summary,
            search_text=search_text,
            experience_descriptions=exp_descriptions,
        )

    def _calculate_years_of_experience(self, parse_result: CVParseResult) -> int:
        """Calculate total years of experience."""
        # First try from description
        description = parse_result.description
        if description:
            years = description.get("total_years_experience")
            if years and years > 0:
                return int(years)

        # Calculate from experience entries
        total_years = 0
        for exp in parse_result.experience:
            if not exp or not isinstance(exp, dict):
                continue

            start_year = exp.get("startYear")
            end_year = exp.get("endYear")

            if start_year:
                if end_year:
                    total_years += max(0, end_year - start_year)
                elif exp.get("isCurrent"):
                    # Assume current job, use 2024 as end
                    total_years += max(0, 2024 - start_year)

        return min(total_years, 40)  # Cap at 40 years

    def _extract_highest_education(
        self, education: list[dict[str, Any]]
    ) -> Optional[EducationLevel]:
        """Extract highest education level."""
        highest = EducationLevel.UNKNOWN

        for edu in education:
            if not edu or not isinstance(edu, dict):
                continue

            title = edu.get("title")
            if not title or not isinstance(title, str):
                continue

            level = infer_education_level(title)

            if level.to_numeric() > highest.to_numeric():
                highest = level

        return highest if highest != EducationLevel.UNKNOWN else None

    def _extract_education_fields(self, education: list[dict[str, Any]]) -> list[str]:
        """Extract fields of study from education."""
        fields = []

        for edu in education[:3]:  # Top 3 education entries
            if not edu or not isinstance(edu, dict):
                continue

            title = edu.get("title")
            if title and isinstance(title, str) and title.lower() not in ["primary", "secondary", "high school"]:
                fields.append(title)

        return fields

    def _extract_preferences(
        self, experience: list[dict[str, Any]]
    ) -> tuple[bool, bool]:
        """Extract remote and contract preferences from experience."""
        open_to_remote = False
        open_to_contract = False

        for exp in experience:
            if not exp or not isinstance(exp, dict):
                continue

            if exp.get("remoteJob"):
                open_to_remote = True
            if exp.get("contractBased"):
                open_to_contract = True

        return open_to_remote, open_to_contract

    def _extract_recent_titles(self, experience: list[dict[str, Any]]) -> list[str]:
        """Extract recent job titles."""
        titles = []

        for exp in experience[:5]:  # Last 5 jobs
            if not exp or not isinstance(exp, dict):
                continue

            title = exp.get("jobTitle")
            if title:
                titles.append(title)

        return titles

    def _extract_current_company(
        self, experience: list[dict[str, Any]]
    ) -> Optional[str]:
        """Extract current company from experience."""
        for exp in experience:
            if not exp or not isinstance(exp, dict):
                continue

            if exp.get("isCurrent") or not exp.get("endYear"):
                return exp.get("company")

        # Fallback to first entry
        if experience and isinstance(experience[0], dict):
            return experience[0].get("company")

        return None

    def _extract_experience_descriptions(
        self, experience: list[dict[str, Any]]
    ) -> list[str]:
        """Extract experience descriptions for semantic matching."""
        descriptions = []

        for exp in experience[:5]:  # Top 5 experiences
            if not exp or not isinstance(exp, dict):
                continue

            desc = exp.get("description")
            if desc:
                descriptions.append(desc)

        return descriptions
