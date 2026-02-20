"""Phase 1 CLI: Dataset Validation and Normalization.

Usage:
    python -m ltr_pipeline.phase1_validation.run_phase1 [options]

Options:
    --jd-input PATH     Path to JD JSONL file
    --cv-input PATH     Path to CV JSONL file
    --output-dir PATH   Output directory
    --limit N           Limit number of records to process
    --verbose           Enable verbose logging
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from ltr_pipeline.config import get_config
from ltr_pipeline.domain.entities import ValidationResult
from ltr_pipeline.phase1_validation.cv_validator import CVValidator
from ltr_pipeline.phase1_validation.jd_validator import JDValidator
from ltr_pipeline.phase1_validation.normalizers import CVNormalizer, JDNormalizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def process_jds(
    input_path: Path,
    output_path: Path,
    limit: int | None = None,
    min_skills: int = 2,
) -> ValidationResult:
    """Process and normalize JD dataset.

    Args:
        input_path: Path to JD JSONL file.
        output_path: Path to output normalized JSONL.
        limit: Optional limit on records to process.
        min_skills: Minimum skills for valid JD.

    Returns:
        ValidationResult with stats.
    """
    validator = JDValidator(min_skills=min_skills)
    normalizer = JDNormalizer()
    result = ValidationResult()

    logger.info(f"Processing JDs from {input_path}")

    with open(input_path, "r", encoding="utf-8") as f_in, open(
        output_path, "w", encoding="utf-8"
    ) as f_out:
        for i, line in enumerate(f_in):
            if limit and i >= limit:
                break

            if i > 0 and i % 1000 == 0:
                logger.info(f"Processed {i} JDs...")

            try:
                record = json.loads(line)
                parse_result = validator.parse_record(record, index=i)
                is_valid = validator.validate(parse_result)

                result.total_records += 1
                if is_valid:
                    result.valid_records += 1
                    normalized = normalizer.normalize(parse_result)
                    f_out.write(normalized.model_dump_json() + "\n")
                else:
                    result.invalid_records += 1
                    for error in parse_result.validation_errors:
                        result.add_error(str(i), "validation", error)

            except json.JSONDecodeError as e:
                result.invalid_records += 1
                result.add_error(str(i), "json", str(e))
            except Exception as e:
                result.invalid_records += 1
                result.add_error(str(i), "processing", str(e))
                logger.warning(f"Error processing JD {i}: {e}")

    stats = validator.get_stats()
    result.field_coverage = {
        "title": (stats["total"] - stats["missing_title"]) / max(1, stats["total"]),
        "skills": (stats["total"] - stats["missing_skills"]) / max(1, stats["total"]),
        "responsibilities": (stats["total"] - stats["missing_responsibilities"])
        / max(1, stats["total"]),
    }

    logger.info(
        f"JD Processing complete: {result.valid_records}/{result.total_records} valid "
        f"({result.success_rate:.1%})"
    )

    return result


def process_cvs(
    input_path: Path,
    output_path: Path,
    limit: int | None = None,
    min_skills: int = 3,
) -> ValidationResult:
    """Process and normalize CV dataset.

    Args:
        input_path: Path to CV JSONL file.
        output_path: Path to output normalized JSONL.
        limit: Optional limit on records to process.
        min_skills: Minimum skills for valid CV.

    Returns:
        ValidationResult with stats.
    """
    validator = CVValidator(min_skills=min_skills)
    normalizer = CVNormalizer()
    result = ValidationResult()

    logger.info(f"Processing CVs from {input_path}")

    # CV file may not be valid JSONL (could be one large JSON)
    # Try to detect format
    with open(input_path, "r", encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)

        if first_char == "[":
            # Array format - load as JSON array
            data = json.load(f)
            records = data if isinstance(data, list) else [data]
        elif first_char == "{":
            # JSONL or single object
            content = f.read()
            # Check if it's a single object or JSONL
            if "\n{" in content:
                # JSONL format
                records = [json.loads(line) for line in content.strip().split("\n") if line.strip()]
            else:
                # Single object
                records = [json.loads(content)]
        else:
            # Try line-by-line
            f.seek(0)
            records = []
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

    if limit:
        records = records[:limit]

    logger.info(f"Found {len(records)} CV records")

    parsed_results = []
    with open(output_path, "w", encoding="utf-8") as f_out:
        for i, record in enumerate(records):
            if i > 0 and i % 100 == 0:
                logger.info(f"Processed {i} CVs...")

            try:
                parse_result = validator.parse_record(record, index=i)
                parsed_results.append(parse_result)
                is_valid = validator.validate(parse_result)

                result.total_records += 1
                if is_valid:
                    result.valid_records += 1
                    normalized = normalizer.normalize(parse_result)
                    f_out.write(normalized.model_dump_json() + "\n")
                else:
                    result.invalid_records += 1
                    for error in parse_result.validation_errors:
                        result.add_error(str(i), "validation", error)

            except Exception as e:
                result.invalid_records += 1
                result.add_error(str(i), "processing", str(e))
                logger.warning(f"Error processing CV {i}: {e}")

    # Calculate field coverage
    result.field_coverage = validator.get_field_coverage(parsed_results)

    logger.info(
        f"CV Processing complete: {result.valid_records}/{result.total_records} valid "
        f"({result.success_rate:.1%})"
    )

    return result


def run_phase1(
    jd_input: Path | None = None,
    cv_input: Path | None = None,
    output_dir: Path | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run Phase 1: Dataset Validation and Normalization.

    Args:
        jd_input: Path to JD JSONL file.
        cv_input: Path to CV JSONL file.
        output_dir: Output directory.
        limit: Optional limit on records to process.

    Returns:
        Dict with validation results.
    """
    config = get_config()

    jd_input = jd_input or config.jd_input_path
    cv_input = cv_input or config.cv_input_path
    output_dir = output_dir or config.phase1_output_dir

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "jd_input": str(jd_input),
            "cv_input": str(cv_input),
            "output_dir": str(output_dir),
            "limit": limit,
        },
    }

    # Process JDs
    logger.info("=" * 60)
    logger.info("PHASE 1.1: Validating and normalizing JDs")
    logger.info("=" * 60)

    jd_output = output_dir / "jd_normalized.jsonl"
    jd_result = process_jds(
        jd_input,
        jd_output,
        limit=limit,
        min_skills=config.min_jd_skills,
    )
    results["jd_validation"] = {
        "total": jd_result.total_records,
        "valid": jd_result.valid_records,
        "invalid": jd_result.invalid_records,
        "success_rate": jd_result.success_rate,
        "field_coverage": jd_result.field_coverage,
        "error_count": len(jd_result.errors),
        "output_file": str(jd_output),
    }

    # Process CVs
    logger.info("")
    logger.info("=" * 60)
    logger.info("PHASE 1.2: Validating and normalizing CVs")
    logger.info("=" * 60)

    cv_output = output_dir / "cv_normalized.jsonl"
    cv_result = process_cvs(
        cv_input,
        cv_output,
        limit=limit,
        min_skills=config.min_cv_skills,
    )
    results["cv_validation"] = {
        "total": cv_result.total_records,
        "valid": cv_result.valid_records,
        "invalid": cv_result.invalid_records,
        "success_rate": cv_result.success_rate,
        "field_coverage": cv_result.field_coverage,
        "error_count": len(cv_result.errors),
        "output_file": str(cv_output),
    }

    # Save validation report
    report_path = output_dir / "validation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info("")
    logger.info("=" * 60)
    logger.info("PHASE 1 COMPLETE")
    logger.info("=" * 60)
    logger.info(f"JDs: {jd_result.valid_records}/{jd_result.total_records} valid")
    logger.info(f"CVs: {cv_result.valid_records}/{cv_result.total_records} valid")
    logger.info(f"Report saved to: {report_path}")

    return results


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Phase 1: Dataset Validation and Normalization"
    )
    parser.add_argument(
        "--jd-input",
        type=Path,
        help="Path to JD JSONL file",
    )
    parser.add_argument(
        "--cv-input",
        type=Path,
        help="Path to CV JSONL file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit number of records to process",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        run_phase1(
            jd_input=args.jd_input,
            cv_input=args.cv_input,
            output_dir=args.output_dir,
            limit=args.limit,
        )
        return 0
    except Exception as e:
        logger.error(f"Phase 1 failed: {e}")
        raise


if __name__ == "__main__":
    sys.exit(main())
