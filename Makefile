.PHONY: install clean test lint help

# Default target
help:
	@echo "Candidate Ranking Pipeline"
	@echo ""
	@echo "Usage:"
	@echo "  make install    Install dependencies"
	@echo "  make test       Run tests"
	@echo "  make lint       Run linters"
	@echo "  make clean      Clean artifacts"
	@echo ""

# Install dependencies
install:
	pip install -r requirements.txt

# Install dev dependencies
install-dev:
	pip install -r requirements.txt
	pip install pytest black flake8 isort

# Run tests
test:
	pytest tests/ -v

# Run tests with coverage
test-cov:
	pytest tests/ -v --cov=scripts --cov-report=html --cov-report=term

# Run linters
lint:
	black src/ notebooks/ --check
	flake8 src/
	isort src/ --check-only

# Format code
format:
	black src/ notebooks/
	isort src/

# Clean artifacts
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ipynb_checkpoints" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf logs/*.log 2>/dev/null || true

# Run jupyter notebook
notebook:
	jupyter notebook notebooks/

# Create virtual environment
venv:
	python -m venv .venv
	@echo "Run 'source .venv/bin/activate' to activate"
