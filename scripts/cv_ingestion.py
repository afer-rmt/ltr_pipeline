#!/usr/bin/env python3
"""
CV Ingestion Script

Fetches CV data from the Matcher AI API and saves processed results.
Reads CV URLs from a CSV file and sends them to the API for extraction.

Usage:
    python scripts/cv_ingestion.py
    python scripts/cv_ingestion.py --input data/raw/all_cvs.csv --output data/processed/cv_vespa
    python scripts/cv_ingestion.py --config config/config.yaml
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
import yaml
from dotenv import load_dotenv

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def setup_logging(log_file: str = None, verbose: bool = False) -> logging.Logger:
    """Configure logging for the script."""
    log_level = logging.DEBUG if verbose else logging.INFO
    
    handlers = [logging.StreamHandler()]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=handlers
    )
    return logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def get_token(client_id: str, client_secret: str, token_url: str) -> str:
    """Get OAuth2 access token from IAM server."""
    response = requests.post(
        token_url,
        data={
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
        }
    )
    response.raise_for_status()
    return response.json()['access_token']


def process_cv(
    cv_url: str,
    api_url: str,
    token: str,
    output_file: Path,
    timeout: int = 120
) -> dict:
    """
    Process a single CV through the API.
    
    Returns:
        dict with keys: success, http_code, bytes, elapsed, error
    """
    payload = {
        "cv_url": cv_url,
        "sections": ["FULL_PROFILE"]
    }
    
    cmd = [
        "curl",
        "-sS",
        "-o", str(output_file),
        "-w", "%{http_code}",
        "-X", "POST",
        "--max-time", str(timeout),
        api_url,
        "-H", "accept: application/json",
        "-H", "Content-Type: application/json",
        "-H", f"Authorization: Bearer {token}",
        "-d", json.dumps(payload),
    ]
    
    start_time = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - start_time
    
    http_code = result.stdout.strip()
    file_size = output_file.stat().st_size if output_file.exists() else -1
    
    return {
        "success": result.returncode == 0 and http_code == "200",
        "http_code": http_code,
        "bytes": file_size,
        "elapsed": elapsed,
        "error": result.stderr if result.returncode != 0 else None
    }


def run_ingestion(
    input_csv: str,
    output_dir: str,
    api_url: str,
    token: str,
    url_column: str = "url",
    timeout: int = 120,
    logger: logging.Logger = None
) -> dict:
    """
    Run the full CV ingestion pipeline.
    
    Args:
        input_csv: Path to CSV file with CV URLs
        output_dir: Directory to save processed CVs
        api_url: API endpoint URL
        token: OAuth2 access token
        url_column: Name of the column containing URLs
        timeout: Request timeout in seconds
        logger: Logger instance
    
    Returns:
        dict with statistics: total, success, errors, elapsed
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    # Load CV URLs
    df = pd.read_csv(input_csv)
    total = len(df)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Statistics
    success_count = 0
    error_count = 0
    start_time = time.time()
    
    logger.info("=" * 60)
    logger.info(f"Starting CV extraction at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Total CVs to process: {total}")
    logger.info(f"Input: {input_csv}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"API URL: {api_url}")
    logger.info("=" * 60)
    
    for idx, cv_url in enumerate(df[url_column]):
        out_file = output_path / f"cv_{idx + 1}.json"
        
        logger.info(f"[{idx + 1}/{total}] Processing: {cv_url[:60]}...")
        
        result = process_cv(cv_url, api_url, token, out_file, timeout)
        
        if result["success"]:
            success_count += 1
            logger.info(f"  SUCCESS - HTTP {result['http_code']}, {result['bytes']} bytes, {result['elapsed']:.2f}s")
        else:
            error_count += 1
            logger.error(f"  FAILED - HTTP {result['http_code']}, {result['elapsed']:.2f}s")
            if result["error"]:
                logger.error(f"  Error: {result['error']}")
        
        # Progress summary every 10 items
        if (idx + 1) % 10 == 0:
            elapsed = time.time() - start_time
            avg_time = elapsed / (idx + 1)
            remaining = avg_time * (total - idx - 1)
            logger.info(
                f"  --- Progress: {idx + 1}/{total} ({(idx + 1)/total*100:.1f}%) | "
                f"Success: {success_count} | Errors: {error_count} | "
                f"ETA: {remaining/60:.1f} min ---"
            )
    
    total_elapsed = time.time() - start_time
    
    logger.info("=" * 60)
    logger.info(f"COMPLETED at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Total time: {total_elapsed/60:.2f} minutes")
    logger.info(f"Processed: {total} CVs")
    logger.info(f"Success: {success_count} ({success_count/total*100:.1f}%)")
    logger.info(f"Errors: {error_count} ({error_count/total*100:.1f}%)")
    logger.info(f"Average time per CV: {total_elapsed/total:.2f}s")
    logger.info(f"Files saved in: {output_path.resolve()}")
    logger.info("=" * 60)
    
    return {
        "total": total,
        "success": success_count,
        "errors": error_count,
        "elapsed": total_elapsed
    }


def main():
    parser = argparse.ArgumentParser(
        description="CV Ingestion - Extract CV data from Matcher AI API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        "--input", "-i",
        default="data/raw/all_cvs.csv",
        help="Input CSV file with CV URLs (default: data/raw/all_cvs.csv)"
    )
    parser.add_argument(
        "--output", "-o",
        default="data/processed/cv_vespa",
        help="Output directory for processed CVs (default: data/processed/cv_vespa)"
    )
    parser.add_argument(
        "--config", "-c",
        default="config/config.yaml",
        help="Configuration file path (default: config/config.yaml)"
    )
    parser.add_argument(
        "--url-column",
        default="url",
        help="Column name containing CV URLs (default: url)"
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Request timeout in seconds (default: 120)"
    )
    parser.add_argument(
        "--log-file",
        default="logs/cv_ingestion.log",
        help="Log file path (default: logs/cv_ingestion.log)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Environment file path (default: .env)"
    )
    
    args = parser.parse_args()
    
    # Change to project root
    os.chdir(PROJECT_ROOT)
    
    # Load environment variables from .env file
    env_path = PROJECT_ROOT / args.env_file
    if env_path.exists():
        load_dotenv(env_path)
    else:
        print(f"Warning: .env file not found at {env_path}")
    
    # Setup logging
    logger = setup_logging(args.log_file, args.verbose)
    
    try:
        # Get credentials from environment variables
        client_id = os.getenv("CLIENT_ID")
        client_secret = os.getenv("CLIENT_SECRET")
        token_url = os.getenv("TOKEN_URL")
        api_base_url = os.getenv("API_BASE_URL")
        
        # Validate required environment variables
        missing_vars = []
        if not client_id:
            missing_vars.append("CLIENT_ID")
        if not client_secret:
            missing_vars.append("CLIENT_SECRET")
        if not token_url:
            missing_vars.append("TOKEN_URL")
        if not api_base_url:
            missing_vars.append("API_BASE_URL")
        
        if missing_vars:
            logger.error(f"Missing required environment variables: {', '.join(missing_vars)}")
            logger.error("Please check your .env file")
            sys.exit(1)
        
        api_url = f"{api_base_url}/matcher-ai/api/v1/candidates"
        
        # Get access token
        logger.info("Fetching access token...")
        token = get_token(client_id, client_secret, token_url)
        logger.info("Token acquired successfully")
        
        # Run ingestion
        stats = run_ingestion(
            input_csv=args.input,
            output_dir=args.output,
            api_url=api_url,
            token=token,
            url_column=args.url_column,
            timeout=args.timeout,
            logger=logger
        )
        
        # Exit with error code if any failures
        if stats["errors"] > 0:
            sys.exit(1)
            
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        sys.exit(1)
    except requests.exceptions.RequestException as e:
        logger.error(f"API request failed: {e}")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
