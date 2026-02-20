"""Similarity calculation between JD and CV embeddings.

Computes cosine similarity and selects top-K candidates per JD.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.sparse import csr_matrix, save_npz
from tqdm import tqdm

logger = logging.getLogger(__name__)


class SimilarityCalculator:
    """Compute cosine similarity between JD and CV embeddings.

    Optimized for large matrices (e.g., 10K JDs x 251 CVs = 2.5M comparisons).
    """

    def __init__(self, batch_size: int = 500) -> None:
        """Initialize calculator.

        Args:
            batch_size: Batch size for similarity computation.
        """
        self.batch_size = batch_size

    def compute_all_similarities(
        self,
        jd_embeddings: np.ndarray,
        cv_embeddings: np.ndarray,
    ) -> np.ndarray:
        """Compute full similarity matrix.

        Args:
            jd_embeddings: (N_jd, dim) array.
            cv_embeddings: (N_cv, dim) array.

        Returns:
            (N_jd, N_cv) similarity matrix.
        """
        # Normalize for cosine similarity
        jd_norm = jd_embeddings / np.linalg.norm(jd_embeddings, axis=1, keepdims=True)
        cv_norm = cv_embeddings / np.linalg.norm(cv_embeddings, axis=1, keepdims=True)

        # Handle NaN from zero vectors
        jd_norm = np.nan_to_num(jd_norm, 0)
        cv_norm = np.nan_to_num(cv_norm, 0)

        logger.info(
            f"Computing similarity matrix: {jd_norm.shape[0]} x {cv_norm.shape[0]}"
        )

        # Batch computation to manage memory
        n_jd = jd_norm.shape[0]
        similarity_rows = []

        for i in tqdm(range(0, n_jd, self.batch_size), desc="Computing similarities"):
            batch_jd = jd_norm[i : i + self.batch_size]
            # (batch_size, dim) @ (dim, N_cv) = (batch_size, N_cv)
            batch_sim = batch_jd @ cv_norm.T
            similarity_rows.append(batch_sim)

        similarity_matrix = np.vstack(similarity_rows)
        logger.info(f"Similarity matrix shape: {similarity_matrix.shape}")

        return similarity_matrix

    def compute_similarity_single(
        self,
        jd_embedding: np.ndarray,
        cv_embeddings: np.ndarray,
    ) -> np.ndarray:
        """Compute similarity between a single JD and all CVs.

        Args:
            jd_embedding: (dim,) array.
            cv_embeddings: (N_cv, dim) array.

        Returns:
            (N_cv,) similarity scores.
        """
        # Normalize
        jd_norm = jd_embedding / np.linalg.norm(jd_embedding)
        cv_norm = cv_embeddings / np.linalg.norm(cv_embeddings, axis=1, keepdims=True)

        # Handle NaN
        jd_norm = np.nan_to_num(jd_norm, 0)
        cv_norm = np.nan_to_num(cv_norm, 0)

        # Cosine similarity
        return cv_norm @ jd_norm

    def select_top_k_per_jd(
        self,
        similarity_matrix: np.ndarray,
        k: int = 200,
    ) -> dict[int, list[tuple[int, float]]]:
        """Select top-K most similar CVs for each JD.

        Args:
            similarity_matrix: (N_jd, N_cv) array.
            k: Number of top candidates to select per JD.

        Returns:
            Dict mapping jd_index -> [(cv_index, similarity_score), ...].
        """
        n_jd = similarity_matrix.shape[0]
        k = min(k, similarity_matrix.shape[1])

        logger.info(f"Selecting top-{k} CVs for {n_jd} JDs")

        jd_to_cvs: dict[int, list[tuple[int, float]]] = {}

        for jd_idx in tqdm(range(n_jd), desc="Selecting top-K"):
            row = similarity_matrix[jd_idx]
            # Get indices of top-K
            top_k_indices = np.argpartition(row, -k)[-k:]
            # Sort by similarity (descending)
            top_k_indices = top_k_indices[np.argsort(row[top_k_indices])[::-1]]

            jd_to_cvs[jd_idx] = [
                (int(cv_idx), float(row[cv_idx])) for cv_idx in top_k_indices
            ]

        return jd_to_cvs

    def save_similarity_matrix(
        self,
        similarity_matrix: np.ndarray,
        output_path: Path,
        threshold: float = 0.3,
    ) -> None:
        """Save similarity matrix as sparse matrix.

        Args:
            similarity_matrix: Dense similarity matrix.
            output_path: Path to save sparse matrix.
            threshold: Only save values above this threshold.
        """
        logger.info(f"Saving sparse similarity matrix to {output_path}")

        # Convert to sparse (only keep values above threshold)
        sparse = similarity_matrix.copy()
        sparse[sparse < threshold] = 0
        sparse_matrix = csr_matrix(sparse)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_npz(output_path, sparse_matrix)

        # Log sparsity stats
        total_elements = similarity_matrix.size
        nonzero_elements = sparse_matrix.nnz
        sparsity = 1 - (nonzero_elements / total_elements)
        logger.info(f"Matrix sparsity: {sparsity:.2%} ({nonzero_elements:,} non-zero)")
