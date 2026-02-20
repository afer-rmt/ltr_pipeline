"""Phase 2: Similarity-Based Grouping (JD → Top CVs)."""

from ltr_pipeline.phase2_similarity.candidate_selector import CandidateSelector
from ltr_pipeline.phase2_similarity.embedding_generator import BatchEmbeddingGenerator
from ltr_pipeline.phase2_similarity.similarity_calculator import SimilarityCalculator

__all__ = [
    "BatchEmbeddingGenerator",
    "SimilarityCalculator",
    "CandidateSelector",
]
