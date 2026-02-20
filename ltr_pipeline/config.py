"""Configuration for LTR pipeline."""

from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class LTRPipelineConfig(BaseSettings):
    """Configuration for LTR dataset generation pipeline."""

    # Data paths
    jd_input_path: Path = Field(
        default=Path("test_output/jd_phi_3_synthetic_template_10k_v1.jsonl"),
        description="Path to JD dataset (JSONL)",
    )
    cv_input_path: Path = Field(
        default=Path("test_output/raw_cvs_json.jsonl"),
        description="Path to CV dataset (JSONL)",
    )

    # Output paths
    output_dir: Path = Field(default=Path("data"), description="Base output directory")

    @property
    def phase1_output_dir(self) -> Path:
        """Phase 1 output directory."""
        return self.output_dir / "phase1_output"

    @property
    def phase2_output_dir(self) -> Path:
        """Phase 2 output directory."""
        return self.output_dir / "phase2_output"

    @property
    def phase3_output_dir(self) -> Path:
        """Phase 3 output directory."""
        return self.output_dir / "phase3_output"

    # Phase 1: Validation
    min_jd_skills: int = Field(default=2, description="Minimum skills required for valid JD")
    min_cv_skills: int = Field(default=3, description="Minimum skills required for valid CV")

    # Phase 2: Similarity
    embedding_model: str = Field(
        default="all-mpnet-base-v2", description="SentenceTransformer model name"
    )
    embedding_dimension: int = Field(default=768, description="Embedding dimension")
    embedding_batch_size: int = Field(default=64, description="Batch size for embedding")
    similarity_batch_size: int = Field(default=500, description="Batch size for similarity calc")
    top_k_candidates: int = Field(default=200, description="Top-K candidates per JD")

    # Phase 3: Labeling
    sample_jds: Optional[int] = Field(
        default=500, description="Number of JDs to sample (None for all)"
    )
    top_k_for_labeling: int = Field(
        default=100, description="Top-K candidates per JD for labeling"
    )
    neighbor_comparisons: int = Field(
        default=8, description="Number of neighbor comparisons per candidate"
    )
    hard_negative_comparisons: int = Field(
        default=3, description="Number of hard negative comparisons"
    )
    hard_negative_top_k: int = Field(
        default=20, description="Top-K range for hard negative sampling"
    )
    llm_batch_size: int = Field(default=10, description="Batch size for LLM calls")
    llm_max_concurrent: int = Field(default=5, description="Max concurrent LLM calls")
    llm_rate_limit_delay: float = Field(default=0.1, description="Delay between LLM batches")

    # Grade thresholds (percentile-based)
    grade_3_percentile: float = Field(default=0.95, description="Top 5% -> Grade 3")
    grade_2_percentile: float = Field(default=0.80, description="Top 20% -> Grade 2")
    grade_1_percentile: float = Field(default=0.50, description="Top 50% -> Grade 1")

    # Confidence weights for score accumulation
    confidence_weight_high: float = Field(default=1.0, description="Weight for high confidence")
    confidence_weight_medium: float = Field(default=0.5, description="Weight for medium confidence")
    confidence_weight_low: float = Field(default=0.25, description="Weight for low confidence")

    # Checkpoint settings
    checkpoint_interval: int = Field(
        default=100, description="Save checkpoint every N comparisons"
    )

    model_config = {
        "env_prefix": "LTR_",
        "env_file": ".env",
        "extra": "ignore",  # Ignore extra env vars from .env file
    }


# Location mappings for normalization
LOCATION_TO_COUNTRY_CODE: dict[str, str] = {
    # US
    "new york": "US",
    "san francisco": "US",
    "los angeles": "US",
    "chicago": "US",
    "seattle": "US",
    "austin": "US",
    "boston": "US",
    "united states": "US",
    "usa": "US",
    "america": "US",
    # UK
    "london": "GB",
    "manchester": "GB",
    "birmingham": "GB",
    "united kingdom": "GB",
    "uk": "GB",
    "england": "GB",
    # Germany
    "berlin": "DE",
    "munich": "DE",
    "frankfurt": "DE",
    "hamburg": "DE",
    "germany": "DE",
    # France
    "paris": "FR",
    "lyon": "FR",
    "france": "FR",
    # Canada
    "toronto": "CA",
    "vancouver": "CA",
    "montreal": "CA",
    "canada": "CA",
    # Australia
    "sydney": "AU",
    "melbourne": "AU",
    "australia": "AU",
    # India
    "bangalore": "IN",
    "mumbai": "IN",
    "delhi": "IN",
    "hyderabad": "IN",
    "india": "IN",
    # Singapore
    "singapore": "SG",
    # UAE
    "dubai": "AE",
    "abu dhabi": "AE",
    "uae": "AE",
    # Netherlands
    "amsterdam": "NL",
    "netherlands": "NL",
    # Ireland
    "dublin": "IE",
    "ireland": "IE",
    # Switzerland
    "zurich": "CH",
    "geneva": "CH",
    "switzerland": "CH",
    # Remote
    "remote": "REMOTE",
    "anywhere": "REMOTE",
    "global": "REMOTE",
}

COUNTRY_CODE_TO_CONTINENT: dict[str, str] = {
    # North America
    "US": "NORTH_AMERICA",
    "CA": "NORTH_AMERICA",
    "MX": "NORTH_AMERICA",
    # Europe
    "GB": "EUROPE",
    "DE": "EUROPE",
    "FR": "EUROPE",
    "NL": "EUROPE",
    "IE": "EUROPE",
    "CH": "EUROPE",
    "ES": "EUROPE",
    "IT": "EUROPE",
    "PL": "EUROPE",
    "SE": "EUROPE",
    "NO": "EUROPE",
    "DK": "EUROPE",
    "FI": "EUROPE",
    "BE": "EUROPE",
    "AT": "EUROPE",
    "PT": "EUROPE",
    "LU": "EUROPE",
    "RO": "EUROPE",
    # Asia
    "IN": "ASIA",
    "SG": "ASIA",
    "JP": "ASIA",
    "CN": "ASIA",
    "KR": "ASIA",
    "HK": "ASIA",
    "TW": "ASIA",
    "TH": "ASIA",
    "PH": "ASIA",
    "MY": "ASIA",
    "ID": "ASIA",
    "VN": "ASIA",
    "AE": "ASIA",
    "IL": "ASIA",
    # Oceania
    "AU": "OCEANIA",
    "NZ": "OCEANIA",
    # South America
    "BR": "SOUTH_AMERICA",
    "AR": "SOUTH_AMERICA",
    "CL": "SOUTH_AMERICA",
    "CO": "SOUTH_AMERICA",
    # Africa
    "ZA": "AFRICA",
    "NG": "AFRICA",
    "KE": "AFRICA",
    "EG": "AFRICA",
    # Special
    "REMOTE": "REMOTE",
}

# Education level patterns for parsing
EDUCATION_PATTERNS: dict[str, list[str]] = {
    "DOCTORATE": ["phd", "ph.d", "doctor", "doctorate", "d.phil"],
    "MASTER": ["master", "mba", "m.s.", "m.sc", "msc", "ma", "meng"],
    "BACHELOR": ["bachelor", "b.s.", "b.sc", "bsc", "ba", "beng", "undergraduate"],
    "ASSOCIATE": ["associate", "diploma", "hnd"],
    "HIGH_SCHOOL": ["high school", "secondary", "a-level", "gcse"],
}

# Experience level patterns for parsing
EXPERIENCE_PATTERNS: dict[str, list[str]] = {
    "JUNIOR": ["junior", "entry", "graduate", "intern", "trainee", "0-2 years", "1-2 years"],
    "MID": ["mid-level", "mid level", "intermediate", "2-5 years", "3-5 years"],
    "SENIOR": ["senior", "sr.", "experienced", "5-8 years", "6-10 years"],
    "STAFF": ["staff", "lead", "principal", "8-12 years", "10+ years"],
    "PRINCIPAL": ["principal", "architect", "director", "15+ years"],
}

# Contract type patterns
CONTRACT_PATTERNS: dict[str, list[str]] = {
    "FULL_TIME": ["full-time", "full time", "permanent", "regular"],
    "PART_TIME": ["part-time", "part time"],
    "CONTRACT": ["contract", "contractor", "freelance", "consulting"],
    "INTERNSHIP": ["intern", "internship", "trainee"],
}

# Remote policy patterns
REMOTE_PATTERNS: dict[str, list[str]] = {
    "FULLY_REMOTE": ["fully remote", "100% remote", "remote only", "work from anywhere"],
    "HYBRID": ["hybrid", "flexible", "partial remote"],
    "ON_SITE": ["on-site", "onsite", "in-office", "office-based"],
}


def get_config() -> LTRPipelineConfig:
    """Get pipeline configuration."""
    return LTRPipelineConfig()
