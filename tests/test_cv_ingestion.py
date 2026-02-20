"""
Tests for CV Ingestion Script

Run with: pytest tests/test_cv_ingestion.py -v
"""

import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pandas as pd
import pytest
import requests

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from cv_ingestion import (
    get_token,
    load_config,
    process_cv,
    run_ingestion,
    setup_logging,
)


class TestSetupLogging:
    """Tests for setup_logging function."""

    def test_setup_logging_returns_logger(self):
        """Should return a logger instance."""
        # Reset logging handlers to ensure clean state
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
        
        logger = setup_logging()
        assert isinstance(logger, logging.Logger)

    def test_setup_logging_verbose_sets_debug_level(self):
        """Verbose mode should set DEBUG level."""
        # Reset logging handlers to ensure clean state
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
        
        logger = setup_logging(verbose=True)
        # Check that the root logger level is DEBUG
        assert logging.root.level == logging.DEBUG

    def test_setup_logging_creates_log_file(self):
        """Should create log file if specified."""
        # Reset logging handlers to ensure clean state
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "test.log"
            setup_logging(log_file=str(log_file))
            # Log something to ensure file is created
            logging.info("test message")
            assert log_file.exists()


class TestLoadConfig:
    """Tests for load_config function."""

    def test_load_config_reads_yaml(self):
        """Should load and parse YAML config."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("api:\n  base_url: http://test.com\n  timeout: 60\n")
            f.flush()
            
            config = load_config(f.name)
            
            assert config["api"]["base_url"] == "http://test.com"
            assert config["api"]["timeout"] == 60
            
            os.unlink(f.name)

    def test_load_config_file_not_found(self):
        """Should raise FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/config.yaml")


class TestGetToken:
    """Tests for get_token function."""

    @patch('cv_ingestion.requests.post')
    def test_get_token_success(self, mock_post):
        """Should return access token on successful auth."""
        mock_response = Mock()
        mock_response.json.return_value = {"access_token": "test_token_123"}
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response

        token = get_token("client_id", "client_secret", "https://auth.example.com/token")

        assert token == "test_token_123"
        mock_post.assert_called_once_with(
            "https://auth.example.com/token",
            data={
                "grant_type": "client_credentials",
                "client_id": "client_id",
                "client_secret": "client_secret",
            }
        )

    @patch('cv_ingestion.requests.post')
    def test_get_token_auth_failure(self, mock_post):
        """Should raise exception on auth failure."""
        mock_response = Mock()
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError("401 Unauthorized")
        mock_post.return_value = mock_response

        with pytest.raises(requests.exceptions.HTTPError):
            get_token("bad_client", "bad_secret", "https://auth.example.com/token")


class TestProcessCV:
    """Tests for process_cv function."""

    @patch('cv_ingestion.subprocess.run')
    def test_process_cv_success(self, mock_run):
        """Should return success result for HTTP 200."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = Path(tmpdir) / "cv_1.json"
            # Create a dummy output file
            output_file.write_text('{"status": "success"}')

            mock_run.return_value = Mock(
                returncode=0,
                stdout="200",
                stderr=""
            )

            result = process_cv(
                cv_url="https://example.com/cv.pdf",
                api_url="https://api.example.com/candidates",
                token="test_token",
                output_file=output_file,
                timeout=30
            )

            assert result["success"] is True
            assert result["http_code"] == "200"
            assert result["bytes"] > 0
            assert result["error"] is None

    @patch('cv_ingestion.subprocess.run')
    def test_process_cv_http_error(self, mock_run):
        """Should return failure for non-200 HTTP status."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = Path(tmpdir) / "cv_1.json"
            output_file.write_text('{"error": "not found"}')

            mock_run.return_value = Mock(
                returncode=0,
                stdout="404",
                stderr=""
            )

            result = process_cv(
                cv_url="https://example.com/cv.pdf",
                api_url="https://api.example.com/candidates",
                token="test_token",
                output_file=output_file
            )

            assert result["success"] is False
            assert result["http_code"] == "404"

    @patch('cv_ingestion.subprocess.run')
    def test_process_cv_curl_failure(self, mock_run):
        """Should return failure when curl command fails."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = Path(tmpdir) / "cv_1.json"

            mock_run.return_value = Mock(
                returncode=1,
                stdout="",
                stderr="Connection refused"
            )

            result = process_cv(
                cv_url="https://example.com/cv.pdf",
                api_url="https://api.example.com/candidates",
                token="test_token",
                output_file=output_file
            )

            assert result["success"] is False
            assert result["error"] == "Connection refused"

    @patch('cv_ingestion.subprocess.run')
    def test_process_cv_builds_correct_command(self, mock_run):
        """Should build curl command with correct parameters."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = Path(tmpdir) / "cv_1.json"
            output_file.write_text('{}')

            mock_run.return_value = Mock(returncode=0, stdout="200", stderr="")

            process_cv(
                cv_url="https://example.com/cv.pdf",
                api_url="https://api.example.com/candidates",
                token="my_token",
                output_file=output_file,
                timeout=60
            )

            # Check the command that was called
            call_args = mock_run.call_args[0][0]
            assert "curl" in call_args
            assert "-X" in call_args
            assert "POST" in call_args
            assert "https://api.example.com/candidates" in call_args
            assert "Authorization: Bearer my_token" in " ".join(call_args)
            assert "--max-time" in call_args
            assert "60" in call_args


class TestRunIngestion:
    """Tests for run_ingestion function."""

    @patch('cv_ingestion.process_cv')
    def test_run_ingestion_processes_all_cvs(self, mock_process):
        """Should process all CVs in the input file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create input CSV
            input_csv = Path(tmpdir) / "input.csv"
            df = pd.DataFrame({
                "url": [
                    "https://example.com/cv1.pdf",
                    "https://example.com/cv2.pdf",
                    "https://example.com/cv3.pdf",
                ]
            })
            df.to_csv(input_csv, index=False)

            output_dir = Path(tmpdir) / "output"

            mock_process.return_value = {
                "success": True,
                "http_code": "200",
                "bytes": 1000,
                "elapsed": 1.0,
                "error": None
            }

            logger = logging.getLogger("test")

            stats = run_ingestion(
                input_csv=str(input_csv),
                output_dir=str(output_dir),
                api_url="https://api.example.com/candidates",
                token="test_token",
                logger=logger
            )

            assert stats["total"] == 3
            assert stats["success"] == 3
            assert stats["errors"] == 0
            assert mock_process.call_count == 3

    @patch('cv_ingestion.process_cv')
    def test_run_ingestion_counts_errors(self, mock_process):
        """Should correctly count successes and failures."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_csv = Path(tmpdir) / "input.csv"
            df = pd.DataFrame({
                "url": [
                    "https://example.com/cv1.pdf",
                    "https://example.com/cv2.pdf",
                    "https://example.com/cv3.pdf",
                ]
            })
            df.to_csv(input_csv, index=False)

            output_dir = Path(tmpdir) / "output"

            # First two succeed, third fails
            mock_process.side_effect = [
                {"success": True, "http_code": "200", "bytes": 1000, "elapsed": 1.0, "error": None},
                {"success": True, "http_code": "200", "bytes": 1000, "elapsed": 1.0, "error": None},
                {"success": False, "http_code": "500", "bytes": 0, "elapsed": 1.0, "error": "Server error"},
            ]

            logger = logging.getLogger("test")

            stats = run_ingestion(
                input_csv=str(input_csv),
                output_dir=str(output_dir),
                api_url="https://api.example.com/candidates",
                token="test_token",
                logger=logger
            )

            assert stats["total"] == 3
            assert stats["success"] == 2
            assert stats["errors"] == 1

    @patch('cv_ingestion.process_cv')
    def test_run_ingestion_creates_output_directory(self, mock_process):
        """Should create output directory if it doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_csv = Path(tmpdir) / "input.csv"
            df = pd.DataFrame({"url": ["https://example.com/cv1.pdf"]})
            df.to_csv(input_csv, index=False)

            output_dir = Path(tmpdir) / "nested" / "output" / "dir"

            mock_process.return_value = {
                "success": True, "http_code": "200", "bytes": 1000, "elapsed": 1.0, "error": None
            }

            run_ingestion(
                input_csv=str(input_csv),
                output_dir=str(output_dir),
                api_url="https://api.example.com/candidates",
                token="test_token"
            )

            assert output_dir.exists()

    @patch('cv_ingestion.process_cv')
    def test_run_ingestion_uses_custom_url_column(self, mock_process):
        """Should use custom URL column name."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_csv = Path(tmpdir) / "input.csv"
            df = pd.DataFrame({
                "cv_link": ["https://example.com/cv1.pdf"]
            })
            df.to_csv(input_csv, index=False)

            output_dir = Path(tmpdir) / "output"

            mock_process.return_value = {
                "success": True, "http_code": "200", "bytes": 1000, "elapsed": 1.0, "error": None
            }

            stats = run_ingestion(
                input_csv=str(input_csv),
                output_dir=str(output_dir),
                api_url="https://api.example.com/candidates",
                token="test_token",
                url_column="cv_link"
            )

            assert stats["total"] == 1

    def test_run_ingestion_missing_column_raises_error(self):
        """Should raise KeyError for missing URL column."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_csv = Path(tmpdir) / "input.csv"
            df = pd.DataFrame({"other_column": ["value"]})
            df.to_csv(input_csv, index=False)

            with pytest.raises(KeyError):
                run_ingestion(
                    input_csv=str(input_csv),
                    output_dir=str(tmpdir),
                    api_url="https://api.example.com/candidates",
                    token="test_token",
                    url_column="url"  # This column doesn't exist
                )


class TestIntegration:
    """Integration tests (require mocking external services)."""

    @patch('cv_ingestion.get_token')
    @patch('cv_ingestion.process_cv')
    def test_full_pipeline_mock(self, mock_process, mock_get_token):
        """Test full pipeline with mocked external calls."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Setup
            input_csv = Path(tmpdir) / "input.csv"
            df = pd.DataFrame({
                "url": [
                    "https://example.com/cv1.pdf",
                    "https://example.com/cv2.pdf",
                ]
            })
            df.to_csv(input_csv, index=False)

            output_dir = Path(tmpdir) / "output"

            mock_get_token.return_value = "mock_token"
            mock_process.return_value = {
                "success": True,
                "http_code": "200",
                "bytes": 5000,
                "elapsed": 2.0,
                "error": None
            }

            # Run
            stats = run_ingestion(
                input_csv=str(input_csv),
                output_dir=str(output_dir),
                api_url="https://api.example.com/candidates",
                token="mock_token"
            )

            # Verify
            assert stats["total"] == 2
            assert stats["success"] == 2
            assert stats["errors"] == 0
            assert output_dir.exists()


# Fixtures for common test data
@pytest.fixture
def sample_config():
    """Sample configuration dictionary."""
    return {
        "api": {
            "base_url": "http://api-smooth.rmt-labs.local",
            "token_url": "https://iam-smooth.rmt-labs.dev/realms/dev/protocol/openid-connect/token",
            "timeout": 120
        },
        "paths": {
            "raw_dir": "data/raw",
            "processed_dir": "data/processed"
        }
    }


@pytest.fixture
def sample_cv_urls():
    """Sample CV URLs for testing."""
    return [
        "https://example.com/cv1.pdf",
        "https://example.com/cv2.pdf",
        "https://example.com/cv3.pdf",
    ]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
