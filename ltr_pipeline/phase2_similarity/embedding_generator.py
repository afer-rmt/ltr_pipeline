"""Batch embedding generation using SentenceTransformers.

Generates 768-dimensional embeddings for JDs and CVs.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from ltr_pipeline.domain.entities import NormalizedCandidate, NormalizedJob

logger = logging.getLogger(__name__)


class BatchEmbeddingGenerator:
    """Generate embeddings for JDs and CVs in batches.

    Features:
    - Batch processing for efficiency
    - Caching to disk (numpy arrays)
    - Progress tracking
    """

    def __init__(
        self,
        model_name: str = "all-mpnet-base-v2",
        batch_size: int = 64,
        device: Optional[str] = None,
    ) -> None:
        """Initialize embedding generator.

        Args:
            model_name: SentenceTransformer model name.
            batch_size: Batch size for embedding generation.
            device: Device to use (None for auto-detect).
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.model: Optional[SentenceTransformer] = None
        self.dimension = 768

    def _load_model(self) -> None:
        """Lazy load the SentenceTransformer model."""
        if self.model is None:
            logger.info(f"Loading SentenceTransformer model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name, device=self.device)
            self.dimension = self.model.get_sentence_embedding_dimension()
            logger.info(f"Model loaded. Dimension: {self.dimension}")

    def _build_text_for_jd(self, job: NormalizedJob) -> str:
        """Build embedding-ready text for a JD.

        Args:
            job: Normalized job.

        Returns:
            Text string for embedding.
        """
        parts = [
            job.title,
            job.job_description_plain[:1000] if job.job_description_plain else "",
            f"Skills: {', '.join(job.skills[:15])}" if job.skills else "",
            f"Must have: {', '.join(job.must_have_skills)}" if job.must_have_skills else "",
            f"Nice to have: {', '.join(job.nice_to_have_skills)}" if job.nice_to_have_skills else "",
        ]
        return " ".join(p for p in parts if p)[:2000]  # Truncate to model limit

    def _build_text_for_cv(self, candidate: NormalizedCandidate) -> str:
        """Build embedding-ready text for a CV.

        Args:
            candidate: Normalized candidate.

        Returns:
            Text string for embedding.
        """
        parts = [
            candidate.candidate_name,
            candidate.headline or "",
            candidate.summary or "",
            f"Skills: {', '.join(candidate.skills[:20])}" if candidate.skills else "",
            f"Roles: {', '.join(candidate.recent_job_titles[:3])}" if candidate.recent_job_titles else "",
            f"Domains: {', '.join(candidate.domain_tags)}" if candidate.domain_tags else "",
        ]
        # Add experience descriptions for richer semantic context
        if candidate.experience_descriptions:
            parts.append(" ".join(candidate.experience_descriptions[:3])[:500])

        return " ".join(p for p in parts if p)[:2000]

    def generate_jd_embeddings(
        self,
        jobs: list[NormalizedJob],
        cache_path: Optional[Path] = None,
    ) -> np.ndarray:
        """Generate embeddings for all JDs.

        Args:
            jobs: List of normalized jobs.
            cache_path: Optional path to cache embeddings.

        Returns:
            numpy array of shape (num_jobs, 768).
        """
        # Check cache first
        if cache_path and cache_path.exists():
            logger.info(f"Loading cached JD embeddings from {cache_path}")
            return np.load(cache_path)

        self._load_model()

        texts = [self._build_text_for_jd(job) for job in jobs]

        logger.info(f"Generating embeddings for {len(texts)} JDs in batches of {self.batch_size}")

        embeddings = []
        for i in tqdm(range(0, len(texts), self.batch_size), desc="JD Embeddings"):
            batch = texts[i : i + self.batch_size]
            batch_emb = self.model.encode(  # type: ignore
                batch, convert_to_numpy=True, show_progress_bar=False
            )
            embeddings.append(batch_emb)

        result = np.vstack(embeddings)

        # Cache to disk
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            logger.info(f"Caching JD embeddings to {cache_path}")
            np.save(cache_path, result)

        return result

    def generate_cv_embeddings(
        self,
        candidates: list[NormalizedCandidate],
        cache_path: Optional[Path] = None,
    ) -> np.ndarray:
        """Generate embeddings for all CVs.

        Args:
            candidates: List of normalized candidates.
            cache_path: Optional path to cache embeddings.

        Returns:
            numpy array of shape (num_candidates, 768).
        """
        # Check cache first
        if cache_path and cache_path.exists():
            logger.info(f"Loading cached CV embeddings from {cache_path}")
            return np.load(cache_path)

        self._load_model()

        texts = [self._build_text_for_cv(cv) for cv in candidates]

        logger.info(f"Generating embeddings for {len(texts)} CVs in batches of {self.batch_size}")

        embeddings = []
        for i in tqdm(range(0, len(texts), self.batch_size), desc="CV Embeddings"):
            batch = texts[i : i + self.batch_size]
            batch_emb = self.model.encode(  # type: ignore
                batch, convert_to_numpy=True, show_progress_bar=False
            )
            embeddings.append(batch_emb)

        result = np.vstack(embeddings)

        # Cache to disk
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            logger.info(f"Caching CV embeddings to {cache_path}")
            np.save(cache_path, result)

        return result

    def generate_text_embeddings(
        self,
        texts: list[str],
        show_progress: bool = True,
    ) -> np.ndarray:
        """Generate embeddings for arbitrary text strings.

        Args:
            texts: List of text strings.
            show_progress: Whether to show progress bar.

        Returns:
            numpy array of shape (num_texts, 768).
        """
        self._load_model()

        embeddings = []
        iterator = range(0, len(texts), self.batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Generating embeddings")

        for i in iterator:
            batch = texts[i : i + self.batch_size]
            batch_emb = self.model.encode(  # type: ignore
                batch, convert_to_numpy=True, show_progress_bar=False
            )
            embeddings.append(batch_emb)

        return np.vstack(embeddings)
