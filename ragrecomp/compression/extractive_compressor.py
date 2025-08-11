"""Extractive compressor using sentence embeddings for relevance ranking."""

import re
import nltk
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
from ..models.embedder import Embedder
from ..models.llm import LanguageModel


class ExtractiveCompressor:
    """Extractive compressor that selects relevant sentences from retrieved documents."""

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        llm: Optional[LanguageModel] = None,
        top_n: int = 3,
        similarity_threshold: float = 0.3,
        min_sentence_length: int = 10,
    ):
        """
        Initialize extractive compressor.

        Args:
            embedder: Embedding model for sentence similarity
            llm: Language model for scoring (optional)
            top_n: Number of top sentences to select
            similarity_threshold: Minimum similarity threshold
            min_sentence_length: Minimum sentence length in characters
        """
        self.embedder = embedder or Embedder()
        self.llm = llm
        self.top_n = top_n
        self.similarity_threshold = similarity_threshold
        self.min_sentence_length = min_sentence_length

        # Download NLTK data if not available
        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            nltk.download("punkt")

    def split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences.

        Args:
            text: Input text

        Returns:
            List of sentences
        """
        try:
            sentences = nltk.sent_tokenize(text)
            # Clean sentences
            sentences = [self._clean_sentence(sent) for sent in sentences]
            # Filter out very short sentences
            sentences = [
                sent for sent in sentences if len(sent) >= self.min_sentence_length
            ]
            return sentences
        except Exception as e:
            print(f"Error splitting into sentences: {e}")
            # Fallback to simple splitting
            sentences = re.split(r"[.!?]+", text)
            sentences = [self._clean_sentence(sent) for sent in sentences]
            sentences = [
                sent for sent in sentences if len(sent) >= self.min_sentence_length
            ]
            return sentences

    def _clean_sentence(self, sentence: str) -> str:
        """Clean and normalize a sentence."""
        # Remove extra whitespace
        sentence = re.sub(r"\s+", " ", sentence).strip()
        # Remove special characters that might interfere with embeddings
        sentence = re.sub(
            r"[^\w\s\.\,\!\?\;\:\-\(\)\[\]\{\}\"\'\/\@\#\$\%\&\*\+\=\<\>\~\`\|\\]",
            "",
            sentence,
        )
        return sentence

    def compute_relevance_scores(
        self, sentences: List[str], query: str, use_llm_scoring: bool = False
    ) -> List[float]:
        """
        Compute relevance scores for sentences based on query.

        Args:
            sentences: List of sentences
            query: Query string
            use_llm_scoring: Whether to use LLM for scoring

        Returns:
            List of relevance scores
        """
        if not sentences:
            return []

        if use_llm_scoring and self.llm:
            return self._compute_llm_scores(sentences, query)
        else:
            return self._compute_embedding_scores(sentences, query)

    def _compute_embedding_scores(
        self, sentences: List[str], query: str
    ) -> List[float]:
        """Compute relevance scores using embeddings."""
        try:
            # Encode query and sentences
            query_embedding = self.embedder.encode_single(query)
            sentence_embeddings = self.embedder.encode(sentences)

            # Compute similarities
            similarities = self.embedder.batch_similarity(
                query_embedding, sentence_embeddings
            )

            return similarities
        except Exception as e:
            print(f"Error computing embedding scores: {e}")
            # Return uniform scores as fallback
            return [0.5] * len(sentences)

    def _compute_llm_scores(self, sentences: List[str], query: str) -> List[float]:
        """Compute relevance scores using LLM."""
        scores = []

        for sentence in sentences:
            try:
                prompt = f"""Rate the relevance of the following sentence to the query on a scale of 0 to 1.

Query: {query}

Sentence: {sentence}

Relevance score:"""

                response = self.llm.generate(prompt, temperature=0.1, max_tokens=10)

                # Extract numerical score from response
                score_match = re.search(r"(\d+\.?\d*)", response)
                if score_match:
                    score = float(score_match.group(1)) / 1.0  # Normalize to 0-1
                    score = max(0.0, min(1.0, score))  # Clamp to 0-1
                else:
                    score = 0.5

                scores.append(score)

            except Exception as e:
                print(f"Error computing LLM score for sentence: {e}")
                scores.append(0.5)

        return scores

    def select_top_sentences(
        self, sentences: List[str], query: str, use_llm_scoring: bool = False
    ) -> List[str]:
        """
        Select top N most relevant sentences.

        Args:
            sentences: List of sentences
            query: Query string
            use_llm_scoring: Whether to use LLM for scoring

        Returns:
            List of top sentences
        """
        if not sentences:
            return []

        # Compute relevance scores
        scores = self.compute_relevance_scores(sentences, query, use_llm_scoring)

        # Create list of (sentence, score) pairs
        sentence_score_pairs = list(zip(sentences, scores))

        # Sort by score (descending)
        sentence_score_pairs.sort(key=lambda x: x[1], reverse=True)

        # Filter by threshold and select top N
        filtered_pairs = [
            (sent, score)
            for sent, score in sentence_score_pairs
            if score >= self.similarity_threshold
        ]

        top_pairs = filtered_pairs[: self.top_n]

        # Return sentences in original order (but only the selected ones)
        selected_sentences = [sent for sent, score in top_pairs]

        return selected_sentences

    def compress(
        self,
        documents: List[str],
        query: str,
        use_llm_scoring: bool = False,
        return_scores: bool = False,
        evaluate: bool = False,
    ) -> Union[str, Tuple[str, List[float]], Dict[str, Any]]:
        """
        Compress documents by extracting relevant sentences.

        Args:
            documents: List of documents
            query: Query string
            use_llm_scoring: Whether to use LLM for scoring
            return_scores: Whether to return relevance scores

        Returns:
            Compressed text or tuple of (compressed_text, scores)
        """
        if not documents:
            if return_scores:
                return "", []
            else:
                return ""

        # Combine documents and split into sentences
        combined_text = "\n\n".join(documents)
        sentences = self.split_into_sentences(combined_text)

        if not sentences:
            if return_scores:
                return "", []
            else:
                return ""

        # Select top sentences
        top_sentences = self.select_top_sentences(sentences, query, use_llm_scoring)

        # Combine selected sentences
        compressed_text = " ".join(top_sentences)

        if evaluate:
            # Evaluate the compression
            evaluation = self.evaluate_compression_quality(
                original_text=combined_text,
                compressed_text=compressed_text,
                query=query,
            )
            return {
                "compressed_text": compressed_text,
                "evaluation": evaluation,
                "selected_sentences": top_sentences,
                "scores": self.compute_relevance_scores(
                    top_sentences, query, use_llm_scoring
                ),
            }
        elif return_scores:
            # Get scores for the selected sentences
            scores = self.compute_relevance_scores(
                top_sentences, query, use_llm_scoring
            )
            return compressed_text, scores
        else:
            return compressed_text

    def should_compress(self, documents: List[str], query: str) -> bool:
        """
        Determine if documents should be compressed.

        Args:
            documents: List of documents
            query: Query string

        Returns:
            True if documents should be compressed
        """
        if not documents:
            return False

        # Check total length
        total_length = sum(len(doc.split()) for doc in documents)

        # Compress if documents are long
        if total_length > 200:  # More than 200 words
            return True

        # Check if query is specific enough to benefit from compression
        query_words = set(query.lower().split())
        if len(query_words) < 2:  # Very general query
            return False

        return True

    def get_compression_stats(
        self, original_text: str, compressed_text: str
    ) -> Dict[str, Any]:
        """
        Get compression statistics.

        Args:
            original_text: Original text
            compressed_text: Compressed text

        Returns:
            Dictionary with compression statistics
        """
        original_words = len(original_text.split())
        compressed_words = len(compressed_text.split())

        compression_ratio = (
            compressed_words / original_words if original_words > 0 else 0
        )

        return {
            "original_words": original_words,
            "compressed_words": compressed_words,
            "compression_ratio": compression_ratio,
            "compression_percentage": (1 - compression_ratio) * 100,
        }

    def evaluate_compression_quality(
        self, original_text: str, compressed_text: str, query: str
    ) -> Dict[str, Any]:
        """
        Evaluate the quality of compression.

        Args:
            original_text: Original text before compression
            compressed_text: Compressed text
            query: User query

        Returns:
            Dictionary with quality metrics
        """
        original_words = len(original_text.split())
        compressed_words = len(compressed_text.split())

        # Calculate compression statistics
        compression_ratio = (
            compressed_words / original_words if original_words > 0 else 0
        )
        compression_percentage = (1 - compression_ratio) * 100

        # Calculate relevance to query
        query_words = set(query.lower().split())
        compressed_words_set = set(compressed_text.lower().split())
        relevance = (
            len(query_words.intersection(compressed_words_set)) / len(query_words)
            if query_words
            else 0
        )

        # Check if compression is too aggressive
        quality_score = 1.0
        issues = []

        if compression_ratio < 0.05:  # Less than 5% of original
            issues.append("Compression too aggressive")
            quality_score -= 0.3
        elif compression_ratio > 0.5:  # More than 50% of original
            issues.append("Insufficient compression")
            quality_score -= 0.1

        if relevance < 0.1:  # Very low relevance
            issues.append("Low relevance to query")
            quality_score -= 0.4

        # Ensure quality score is in valid range
        quality_score = max(0.0, min(1.0, quality_score))

        return {
            "quality_score": quality_score,
            "relevance": relevance,
            "original_words": original_words,
            "compressed_words": compressed_words,
            "compression_ratio": compression_ratio,
            "compression_percentage": compression_percentage,
            "issues": issues,
        }
