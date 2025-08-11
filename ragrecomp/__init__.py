"""
RAG RECOMP - Retrieval-Augmented Language Models with Compression and Selective Augmentation

Based on RECOMP: IMPROVING RETRIEVAL-AUGMENTED LMS WITH COMPRESSION AND SELECTIVE AUGMENTATION
published on arXiv:2310.04408
"""

__version__ = "0.1.0"
__author__ = "RAG RECOMP Team"

# Import main classes
from .recomp_pipeline import RECOMP
from .models.ollama_client import OllamaClient
from .models.embedder import Embedder
from .models.llm import LanguageModel
from .retrieval.bm25_retriever import BM25Retriever
from .compression.extractive_compressor import ExtractiveCompressor
from .compression.abstractive_compressor import AbstractiveCompressor

# Make main classes available at package level
__all__ = [
    "RECOMP",
    "OllamaClient",
    "Embedder",
    "LanguageModel",
    "BM25Retriever",
    "ExtractiveCompressor",
    "AbstractiveCompressor",
]
