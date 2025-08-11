"""Abstractive compressor using language models for query-focused summarization."""

import re
from typing import List, Dict, Any, Optional, Union
from ..models.llm import LanguageModel


class AbstractiveCompressor:
    """Abstractive compressor that generates query-focused summaries."""

    def __init__(
        self,
        llm: Optional[LanguageModel] = None,
        max_summary_length: int = 200,
        min_summary_length: int = 20,
        temperature: float = 0.3,
        relevance_threshold: float = 0.1,
    ):
        """
        Initialize abstractive compressor.

        Args:
            llm: Language model for summarization
            max_summary_length: Maximum summary length in words
            min_summary_length: Minimum summary length in words
            temperature: Sampling temperature
            relevance_threshold: Threshold for determining relevance
        """
        self.llm = llm or LanguageModel()
        self.max_summary_length = max_summary_length
        self.min_summary_length = min_summary_length
        self.temperature = temperature
        self.relevance_threshold = relevance_threshold

    def generate_summary_prompt(self, query: str, documents: List[str]) -> str:
        """
        Generate prompt for summarization.

        Args:
            query: User query
            documents: List of documents

        Returns:
            Prompt string
        """
        combined_docs = "\n\n".join(documents)

        prompt = f"""Based on the following documents, provide a concise summary that focuses on answering the question: "{query}"

The summary should be:
- Focused on the question provided
- Faithful to the information in the documents
- Between {self.min_summary_length} and {self.max_summary_length} words
- Well-written and coherent

Documents:
{combined_docs}

Summary:"""

        return prompt

    def generate_summary(
        self, query: str, documents: List[str], custom_prompt: Optional[str] = None
    ) -> str:
        """
        Generate a query-focused summary.

        Args:
            query: User query
            documents: List of documents
            custom_prompt: Custom prompt for summarization

        Returns:
            Generated summary
        """
        if not documents:
            return ""

        # Use custom prompt if provided, otherwise generate default
        if custom_prompt:
            prompt = custom_prompt
        else:
            prompt = self.generate_summary_prompt(query, documents)

        try:
            summary = self.llm.generate(
                prompt=prompt,
                temperature=self.temperature,
                max_tokens=self.max_summary_length * 2,  # Rough estimate
            )

            # Clean up the summary
            summary = self._clean_summary(summary)

            # Ensure summary meets length requirements
            summary_words = summary.split()
            if len(summary_words) < self.min_summary_length:
                # If too short, try to expand
                summary = self._expand_summary(summary, query, documents)
            elif len(summary_words) > self.max_summary_length:
                # If too long, truncate
                summary = " ".join(summary_words[: self.max_summary_length])

            return summary

        except Exception as e:
            print(f"Error generating summary: {e}")
            return ""

    def _clean_summary(self, summary: str) -> str:
        """Clean and normalize the generated summary."""
        # Remove extra whitespace
        summary = re.sub(r"\s+", " ", summary).strip()

        # Remove common artifacts
        summary = re.sub(r"^Summary:\s*", "", summary, flags=re.IGNORECASE)
        summary = re.sub(r"^Here is a summary:\s*", "", summary, flags=re.IGNORECASE)
        summary = re.sub(r"^The summary is:\s*", "", summary, flags=re.IGNORECASE)

        # Ensure proper sentence endings
        summary = re.sub(r"([.!?])\s*([A-Z])", r"\1 \2", summary)

        return summary

    def _expand_summary(self, summary: str, query: str, documents: List[str]) -> str:
        """Expand a summary that is too short."""
        if not documents:
            return summary

        try:
            expand_prompt = f"""The following summary is too short. Please expand it to be more comprehensive while staying focused on the question: "{query}"

Current summary: {summary}

Documents: {documents[0]}  # Use first document for expansion

Expanded summary:"""

            expanded = self.llm.generate(
                prompt=expand_prompt,
                temperature=self.temperature,
                max_tokens=self.max_summary_length * 2,
            )

            return self._clean_summary(expanded)

        except Exception as e:
            print(f"Error expanding summary: {e}")
            return summary

    def should_compress(self, documents: List[str], query: str) -> bool:
        """
        Determine if documents should be compressed.

        Args:
            documents: List of documents
            query: User query

        Returns:
            True if documents should be compressed
        """
        if not documents:
            return False

        # Check total length
        total_length = sum(len(doc.split()) for doc in documents)

        # Compress if documents are long
        if total_length > 150:  # More than 150 words
            return True

        # Check if query is specific enough
        query_words = set(query.lower().split())
        if len(query_words) < 2:  # Very general query
            return False

        # Check if documents contain relevant information
        relevant_docs = self._find_relevant_documents(documents, query)
        return len(relevant_docs) > 0

    def _find_relevant_documents(self, documents: List[str], query: str) -> List[str]:
        """Find documents that contain relevant information for the query."""
        query_words = set(query.lower().split())
        relevant_docs = []

        for doc in documents:
            doc_words = set(doc.lower().split())
            overlap = len(query_words.intersection(doc_words))

            # Simple heuristic: if there's significant overlap, consider it relevant
            if overlap >= max(1, len(query_words) * 0.2):  # At least 20% overlap
                relevant_docs.append(doc)

        return relevant_docs

    def evaluate_summary_quality(
        self, summary: str, query: str, documents: List[str]
    ) -> Dict[str, Any]:
        """
        Evaluate the quality of a generated summary.

        Args:
            summary: Generated summary
            query: User query
            documents: Original documents

        Returns:
            Dictionary with quality metrics
        """
        if not summary:
            return {"quality_score": 0.0, "issues": ["Empty summary"]}

        issues = []
        quality_score = 1.0

        # Check length
        summary_words = summary.split()
        if len(summary_words) < self.min_summary_length:
            issues.append("Summary too short")
            quality_score -= 0.2
        elif len(summary_words) > self.max_summary_length:
            issues.append("Summary too long")
            quality_score -= 0.1

        # Check relevance to query
        query_words = set(query.lower().split())
        summary_words_set = set(summary.lower().split())
        relevance = (
            len(query_words.intersection(summary_words_set)) / len(query_words)
            if query_words
            else 0
        )

        if relevance < self.relevance_threshold:
            issues.append("Low relevance to query")
            quality_score -= 0.3

        # Check if summary is faithful to documents (simplified check)
        if not self._is_faithful_to_documents(summary, documents):
            issues.append("Potential hallucination")
            quality_score -= 0.2

        # Ensure quality score is in valid range
        quality_score = max(0.0, min(1.0, quality_score))

        return {
            "quality_score": quality_score,
            "relevance": relevance,
            "word_count": len(summary_words),
            "issues": issues,
        }

    def _is_faithful_to_documents(self, summary: str, documents: List[str]) -> bool:
        """
        Simple check if summary is faithful to documents.

        Args:
            summary: Generated summary
            documents: Original documents

        Returns:
            True if summary appears faithful
        """
        if not documents:
            return True

        # Extract key entities from summary
        summary_entities = re.findall(r"\b[A-Z][a-z]+\b", summary)

        # Check if entities appear in documents
        doc_text = " ".join(documents).lower()
        faithful_entities = 0

        for entity in summary_entities:
            if entity.lower() in doc_text:
                faithful_entities += 1

        # If more than 20% of entities are not in documents, consider it unfaithful
        if summary_entities and faithful_entities / len(summary_entities) < 0.8:
            return False

        return True

    def compress(
        self,
        documents: List[str],
        query: str,
        custom_prompt: Optional[str] = None,
        evaluate: bool = False,
    ) -> Union[str, Dict[str, Any]]:
        """
        Compress documents using abstractive summarization.

        Args:
            documents: List of documents
            query: User query
            custom_prompt: Custom prompt for summarization
            evaluate: Whether to evaluate the summary quality

        Returns:
            Compressed text or dictionary with compressed text and evaluation
        """
        if not documents:
            if evaluate:
                return {
                    "summary": "",
                    "evaluation": {"quality_score": 0.0, "issues": ["No documents"]},
                }
            else:
                return ""

        # Generate summary
        summary = self.generate_summary(query, documents, custom_prompt)

        if evaluate:
            evaluation = self.evaluate_summary_quality(summary, query, documents)
            return {"summary": summary, "evaluation": evaluation}
        else:
            return summary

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
