"""Domain entities for LTR pipeline.

Normalized entities matching Vespa schema for candidates and jobs.
"""

import hashlib
import uuid
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, computed_field
from pydantic.alias_generators import to_camel


class ExperienceLevel(str, Enum):
    """Experience level enum matching Vespa schema."""

    JUNIOR = "JUNIOR"
    MID = "MID"
    SENIOR = "SENIOR"
    STAFF = "STAFF"
    PRINCIPAL = "PRINCIPAL"

    @classmethod
    def from_years(cls, years: int) -> "ExperienceLevel":
        """Derive experience level from years of experience."""
        if years <= 2:
            return cls.JUNIOR
        elif years <= 5:
            return cls.MID
        elif years <= 9:
            return cls.SENIOR
        elif years <= 14:
            return cls.STAFF
        else:
            return cls.PRINCIPAL

    def to_numeric(self) -> int:
        """Convert to numeric value for feature extraction."""
        mapping = {
            ExperienceLevel.JUNIOR: 0,
            ExperienceLevel.MID: 1,
            ExperienceLevel.SENIOR: 2,
            ExperienceLevel.STAFF: 3,
            ExperienceLevel.PRINCIPAL: 4,
        }
        return mapping.get(self, 1)


class EducationLevel(str, Enum):
    """Education level enum matching Vespa schema."""

    HIGH_SCHOOL = "HIGH_SCHOOL"
    ASSOCIATE = "ASSOCIATE"
    BACHELOR = "BACHELOR"
    MASTER = "MASTER"
    DOCTORATE = "DOCTORATE"
    UNKNOWN = "UNKNOWN"

    def to_numeric(self) -> int:
        """Convert to numeric value for feature extraction."""
        mapping = {
            EducationLevel.HIGH_SCHOOL: 0,
            EducationLevel.ASSOCIATE: 1,
            EducationLevel.BACHELOR: 2,
            EducationLevel.MASTER: 3,
            EducationLevel.DOCTORATE: 4,
            EducationLevel.UNKNOWN: 1,
        }
        return mapping.get(self, 1)


class NormalizedJob(BaseModel):
    """Normalized JD matching Vespa job.sd schema."""

    model_config = ConfigDict(
        populate_by_name=True,
        alias_generator=to_camel,
    )

    # Identity
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str = Field(..., description="Job title")

    # Company
    company_name: Optional[str] = Field(None, description="Company name")
    company_industry: Optional[str] = Field(None, description="Industry")

    # Content
    job_description_plain: str = Field("", description="Full job description text")
    responsibilities_text: Optional[str] = Field(None, description="Responsibilities")
    requirements_text: Optional[str] = Field(None, description="Requirements")

    # Skills
    skills: list[str] = Field(default_factory=list, description="All skills")
    must_have_skills: list[str] = Field(default_factory=list, description="Required skills")
    nice_to_have_skills: list[str] = Field(default_factory=list, description="Optional skills")
    domain_tags: list[str] = Field(default_factory=list, description="Domain tags")

    # Experience
    experience_level: Optional[ExperienceLevel] = Field(None, description="Required level")
    experience_years_min: Optional[int] = Field(None, description="Min years")
    experience_years_max: Optional[int] = Field(None, description="Max years")

    # Education
    education_level: Optional[EducationLevel] = Field(None, description="Required education")

    # Location
    location: Optional[str] = Field(None, description="Job location")
    country_code: Optional[str] = Field(None, description="ISO country code")
    continent: Optional[str] = Field(None, description="Continent")

    # Policies
    remote_policy: Optional[str] = Field(None, description="Remote policy")
    contract_type: Optional[str] = Field(None, description="Contract type")

    # Search
    search_text: str = Field("", description="BM25-optimized search text")

    # Raw data preserved
    raw_html: Optional[str] = Field(None, description="Original HTML")

    @computed_field
    @property
    def skills_count(self) -> int:
        """Total number of skills."""
        return len(self.skills)

    @classmethod
    def generate_id(cls, title: str, content: str) -> str:
        """Generate deterministic ID from title and content."""
        content_hash = hashlib.md5(f"{title}{content}".encode()).hexdigest()[:12]
        return f"jd-{content_hash}"

    def build_search_text(self) -> str:
        """Build BM25-optimized search text."""
        parts = [
            self.title,
            self.job_description_plain[:1000] if self.job_description_plain else "",
            f"Skills: {', '.join(self.skills[:20])}" if self.skills else "",
        ]
        return " ".join(p for p in parts if p).strip()

    def to_vespa_document(self) -> dict:
        """Convert to Vespa document format."""
        search_text = self.search_text or self.build_search_text()

        doc = {
            "id": self.id,
            "title": self.title,
            "searchText": search_text,
            "companyName": self.company_name,
            "skills": self.skills,
            "mustHaveSkills": self.must_have_skills,
            "niceToHaveSkills": self.nice_to_have_skills,
            "experienceLevel": self.experience_level.value if self.experience_level else None,
            "experienceYearsMin": self.experience_years_min,
            "experienceYearsMax": self.experience_years_max,
            "educationLevel": self.education_level.value if self.education_level else None,
            "remotePolicy": self.remote_policy,
            "contractType": self.contract_type,
            "countryCode": self.country_code,
            "continent": self.continent,
            "domainTags": self.domain_tags,
        }

        return {k: v for k, v in doc.items() if v is not None}


class NormalizedCandidate(BaseModel):
    """Normalized CV matching Vespa candidate.sd schema."""

    model_config = ConfigDict(
        populate_by_name=True,
        alias_generator=to_camel,
    )

    # Identity
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    candidate_name: str = Field(..., description="Full name")
    headline: Optional[str] = Field(None, description="Professional headline")
    current_company: Optional[str] = Field(None, description="Current company")

    # Skills
    skills: list[str] = Field(default_factory=list, description="All skills flat list")
    skills_by_category: dict[str, list[str]] = Field(
        default_factory=dict, description="Skills by category (TECHNICAL, MANAGEMENT, SOFT)"
    )

    # Experience
    years_of_experience: int = Field(0, description="Total years")
    experience_level: Optional[ExperienceLevel] = Field(None, description="Derived level")
    experience_years_min: Optional[int] = Field(None, description="Min years range")
    experience_years_max: Optional[int] = Field(None, description="Max years range")

    # Education
    highest_education_level: Optional[EducationLevel] = Field(None, description="Highest degree")
    education_fields: list[str] = Field(default_factory=list, description="Fields of study")

    # Location
    residence_country_code: Optional[str] = Field(None, description="ISO country code")
    residence_country_name: Optional[str] = Field(None, description="Country name")
    continent: Optional[str] = Field(None, description="Continent")

    # Preferences
    open_to_remote: bool = Field(False, description="Open to remote work")
    open_to_contract: bool = Field(False, description="Open to contract work")

    # Role classification
    domain_tags: list[str] = Field(default_factory=list, description="Domain expertise")
    primary_role_families: list[str] = Field(default_factory=list, description="Role families")
    top_strengths: list[str] = Field(default_factory=list, description="Key strengths")
    recent_job_titles: list[str] = Field(default_factory=list, description="Recent titles")

    # Content
    summary: Optional[str] = Field(None, description="Professional summary")
    search_text: str = Field("", description="BM25-optimized search text")

    # Raw experience for detailed matching
    experience_descriptions: list[str] = Field(
        default_factory=list, description="Experience descriptions for semantic matching"
    )

    @computed_field
    @property
    def skills_count(self) -> int:
        """Total number of skills."""
        return len(self.skills)

    @classmethod
    def generate_id(cls, name: str) -> str:
        """Generate ID from candidate name."""
        return name.lower().replace(" ", "-").replace(".", "")

    def build_search_text(self) -> str:
        """Build BM25-optimized search text."""
        parts = [
            self.candidate_name,
            self.headline or "",
            self.summary or "",
            f"Skills: {', '.join(self.skills[:25])}" if self.skills else "",
            f"Roles: {', '.join(self.recent_job_titles[:3])}" if self.recent_job_titles else "",
        ]
        return " ".join(p for p in parts if p).strip()

    def to_vespa_document(self) -> dict:
        """Convert to Vespa document format."""
        search_text = self.search_text or self.build_search_text()

        doc = {
            "id": self.id,
            "candidateName": self.candidate_name,
            "headline": self.headline,
            "currentCompany": self.current_company,
            "skills": self.skills,
            "yearsOfExperience": self.years_of_experience,
            "experienceLevel": self.experience_level.value if self.experience_level else None,
            "experienceYearsMin": self.experience_years_min,
            "experienceYearsMax": self.experience_years_max,
            "highestEducationLevel": (
                self.highest_education_level.value if self.highest_education_level else None
            ),
            "educationFields": self.education_fields,
            "residenceCountryCode": self.residence_country_code,
            "residenceCountryName": self.residence_country_name,
            "continent": self.continent,
            "openToRemote": self.open_to_remote,
            "openToContract": self.open_to_contract,
            "domainTags": self.domain_tags,
            "primaryRoleFamilies": self.primary_role_families,
            "topStrengths": self.top_strengths,
            "recentJobTitles": self.recent_job_titles,
            "searchText": search_text,
        }

        return {k: v for k, v in doc.items() if v is not None}


class ValidationResult(BaseModel):
    """Result of dataset validation."""

    total_records: int = 0
    valid_records: int = 0
    invalid_records: int = 0
    errors: list[dict] = Field(default_factory=list)
    field_coverage: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)

    @property
    def success_rate(self) -> float:
        """Calculate validation success rate."""
        if self.total_records == 0:
            return 0.0
        return self.valid_records / self.total_records

    def add_error(self, record_id: str, field: str, message: str) -> None:
        """Add a validation error."""
        self.errors.append({"record_id": record_id, "field": field, "message": message})

    def add_warning(self, message: str) -> None:
        """Add a validation warning."""
        self.warnings.append(message)
