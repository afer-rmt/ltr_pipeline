"""JD Dataset Validator.

Parses JDs from OpenAI message format with HTML content.
"""

import logging
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class JDParseResult:
    """Result of parsing a single JD from HTML."""

    title: str = ""
    role_description: str = ""
    location: str = ""
    contract_type: str = ""
    start_date: str = ""
    industry: str = ""
    responsibilities: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    raw_text: str = ""
    is_valid: bool = False
    validation_errors: list[str] = field(default_factory=list)
    record_index: int = 0


class JDHTMLParser(HTMLParser):
    """Custom HTML parser for synthetic JD templates."""

    def __init__(self) -> None:
        super().__init__()
        self.current_tag = ""
        self.current_section = ""
        self.result = JDParseResult()
        self.in_list = False
        self.list_items: list[str] = []
        self._text_buffer: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        """Handle opening tags."""
        self.current_tag = tag.lower()
        if tag.lower() == "ul":
            self.in_list = True
            self.list_items = []

    def handle_endtag(self, tag: str) -> None:
        """Handle closing tags."""
        tag_lower = tag.lower()
        if tag_lower == "ul":
            self.in_list = False
            # Assign list items to appropriate section
            section_lower = self.current_section.lower()
            if "responsibilit" in section_lower or "key responsibilit" in section_lower:
                self.result.responsibilities = self.list_items.copy()
            elif "skill" in section_lower or "experience" in section_lower:
                self.result.skills = self.list_items.copy()
        self.current_tag = ""

    def handle_data(self, data: str) -> None:
        """Handle text content."""
        data = data.strip()
        if not data:
            return

        tag = self.current_tag

        if tag == "h1":
            self.result.title = data
        elif tag == "h2":
            self.current_section = data
        elif self.in_list and tag == "li":
            self.list_items.append(data)
        elif tag in ("p", "span", "div", "b"):
            self.result.raw_text += f" {data}"
            # Parse metadata from text
            self._extract_metadata(data)
        elif tag == "":
            # Text outside tags (e.g., after <br>)
            self.result.raw_text += f" {data}"
            self._extract_metadata(data)

    def _extract_metadata(self, text: str) -> None:
        """Extract structured metadata from text."""
        text_lower = text.lower()

        # Location
        if "location:" in text_lower:
            match = re.search(r"location:\s*([^<\n]+)", text, re.IGNORECASE)
            if match:
                self.result.location = match.group(1).strip()

        # Position type / Contract
        if "position type:" in text_lower or "contract type:" in text_lower:
            match = re.search(
                r"(?:position|contract)\s*type:\s*([^<\n]+)", text, re.IGNORECASE
            )
            if match:
                self.result.contract_type = match.group(1).strip()

        # Start date
        if "start date:" in text_lower:
            match = re.search(r"start\s*date:\s*([^<\n]+)", text, re.IGNORECASE)
            if match:
                self.result.start_date = match.group(1).strip()

        # Industry
        if "industry:" in text_lower:
            match = re.search(r"industry:\s*([^<\n]+)", text, re.IGNORECASE)
            if match:
                self.result.industry = match.group(1).strip()


class JDValidator:
    """Validates and parses JD dataset from OpenAI message format."""

    REQUIRED_FIELDS = ["title"]
    RECOMMENDED_FIELDS = ["skills", "responsibilities"]

    def __init__(self, min_skills: int = 2) -> None:
        """Initialize validator.

        Args:
            min_skills: Minimum skills required for a valid JD.
        """
        self.min_skills = min_skills
        self.stats = {
            "total": 0,
            "valid": 0,
            "invalid": 0,
            "missing_title": 0,
            "missing_skills": 0,
            "missing_responsibilities": 0,
            "parse_errors": 0,
        }

    def parse_record(self, record: dict[str, Any], index: int = 0) -> JDParseResult:
        """Parse a single JD record from OpenAI message format.

        Args:
            record: JD record with 'messages' field.
            index: Record index for error reporting.

        Returns:
            JDParseResult with parsed data.
        """
        result = JDParseResult(record_index=index)
        self.stats["total"] += 1

        # Extract messages
        messages = record.get("messages", [])
        if not messages:
            result.validation_errors.append("No messages found")
            self.stats["parse_errors"] += 1
            return result

        # Find assistant response (HTML content)
        html_content = ""
        user_prompt = ""

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")

            if role == "assistant":
                html_content = content
            elif role == "user":
                user_prompt = content

        if not html_content:
            result.validation_errors.append("No assistant HTML response found")
            self.stats["parse_errors"] += 1
            return result

        # Remove </END> token if present
        html_content = re.sub(r"</END>\s*$", "", html_content)

        # Parse HTML
        parser = JDHTMLParser()
        try:
            parser.feed(html_content)
            result = parser.result
            result.record_index = index
        except Exception as e:
            result.validation_errors.append(f"HTML parse error: {e}")
            self.stats["parse_errors"] += 1
            return result

        # Supplement with user prompt metadata
        self._extract_from_user_prompt(user_prompt, result)

        return result

    def _extract_from_user_prompt(self, user_prompt: str, result: JDParseResult) -> None:
        """Extract additional metadata from user prompt.

        User prompts often contain: "job description for a {TITLE}, that will work in {LOCATION}..."
        """
        if not user_prompt:
            return

        # Extract title if not found in HTML
        if not result.title:
            match = re.search(
                r"job description for (?:a |an )?([^,]+),", user_prompt, re.IGNORECASE
            )
            if match:
                result.title = match.group(1).strip()

        # Extract location
        if not result.location:
            match = re.search(r"will work in ([^.]+)\.", user_prompt, re.IGNORECASE)
            if match:
                result.location = match.group(1).strip()

        # Extract contract type
        if not result.contract_type:
            match = re.search(
                r"will be (?:a |an )?([^,]+)\s*(?:contract|position)",
                user_prompt,
                re.IGNORECASE,
            )
            if match:
                result.contract_type = match.group(1).strip()

    def validate(self, result: JDParseResult) -> bool:
        """Validate a parsed JD result.

        Args:
            result: Parsed JD result.

        Returns:
            True if valid, False otherwise.
        """
        errors = []

        # Required: title
        if not result.title:
            errors.append("Missing title")
            self.stats["missing_title"] += 1

        # Recommended: skills
        if len(result.skills) < self.min_skills:
            errors.append(f"Insufficient skills ({len(result.skills)} < {self.min_skills})")
            self.stats["missing_skills"] += 1

        # Recommended: responsibilities
        if not result.responsibilities:
            self.stats["missing_responsibilities"] += 1

        result.validation_errors.extend(errors)
        result.is_valid = len([e for e in errors if "Missing title" in e]) == 0

        if result.is_valid:
            self.stats["valid"] += 1
        else:
            self.stats["invalid"] += 1

        return result.is_valid

    def get_stats(self) -> dict[str, Any]:
        """Get validation statistics."""
        return self.stats.copy()
