"""BM25-based document retriever."""

import re
import json
from typing import List, Dict, Any, Optional, Tuple, Union
from rank_bm25 import BM25Okapi
import nltk
from collections import Counter


class BM25Retriever:
    """BM25-based document retriever."""

    def __init__(
        self,
        chunk_size: int = 100,
        chunk_overlap: int = 10,
        k1: float = 1.2,
        b: float = 0.75,
    ):
        """
        Initialize BM25 retriever.

        Args:
            chunk_size: Size of document chunks in words
            chunk_overlap: Overlap between chunks in words
            k1: BM25 k1 parameter
            b: BM25 b parameter
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.k1 = k1
        self.b = b

        # Download NLTK data if not available
        try:
            nltk.data.find("tokenizers/punkt")
            nltk.data.find("corpora/stopwords")
        except LookupError:
            nltk.download("punkt")
            nltk.download("stopwords")

        self.documents = []
        self.doc_ids = []
        self.bm25 = None
        self.tokenized_docs = []

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.

        Args:
            text: Input text

        Returns:
            List of tokens
        """
        # Simple tokenization - split by whitespace and punctuation
        tokens = re.findall(r"\b\w+\b", text.lower())

        # Remove stopwords
        from nltk.corpus import stopwords

        stop_words = set(stopwords.words("english"))
        tokens = [token for token in tokens if token not in stop_words]

        return tokens

    def chunk_document(self, text: str, doc_id: str) -> List[Dict[str, Any]]:
        """
        Split document into chunks.

        Args:
            text: Document text
            doc_id: Document ID

        Returns:
            List of chunks with metadata
        """
        words = text.split()
        chunks = []

        if len(words) <= self.chunk_size:
            chunks.append(
                {
                    "id": doc_id,
                    "text": text,
                    "start_idx": 0,
                    "end_idx": len(words),
                    "word_count": len(words),
                }
            )
            return chunks

        # Create overlapping chunks
        start = 0
        chunk_id = 0

        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            chunk_text = " ".join(words[start:end])

            chunks.append(
                {
                    "id": f"{doc_id}_chunk_{chunk_id}",
                    "doc_id": doc_id,
                    "text": chunk_text,
                    "start_idx": start,
                    "end_idx": end,
                    "word_count": end - start,
                }
            )

            start = end - self.chunk_overlap
            chunk_id += 1

            if start >= len(words):
                break

        return chunks

    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """
        Add documents to the retriever.

        Args:
            documents: List of documents with 'id' and 'text' keys
        """
        new_chunks = []

        for doc in documents:
            doc_id = doc["id"]
            text = doc["text"]

            # Chunk the document
            chunks = self.chunk_document(text, doc_id)
            new_chunks.extend(chunks)

        # Add to existing documents
        self.documents.extend(new_chunks)
        self.doc_ids.extend([chunk["id"] for chunk in new_chunks])

        # Tokenize all documents
        self.tokenized_docs = [self.tokenize(chunk["text"]) for chunk in self.documents]

        # Create BM25 index
        self.bm25 = BM25Okapi(self.tokenized_docs, k1=self.k1, b=self.b)

    def search(
        self, query: str, top_k: int = 5, return_scores: bool = False
    ) -> Union[List[Dict[str, Any]], Tuple[List[Dict[str, Any]], List[float]]]:
        """
        Search for relevant documents.

        Args:
            query: Search query
            top_k: Number of top results to return
            return_scores: Whether to return relevance scores

        Returns:
            List of results or tuple of (results, scores)
        """
        if not self.documents or not self.bm25:
            return [] if not return_scores else ([], [])

        # Tokenize query
        query_tokens = self.tokenize(query)

        # Get BM25 scores
        doc_scores = self.bm25.get_scores(query_tokens)

        # Get top-k documents
        top_indices = sorted(
            range(len(doc_scores)), key=lambda i: doc_scores[i], reverse=True
        )[:top_k]

        # Prepare results
        results = []
        scores = []

        for idx in top_indices:
            if doc_scores[idx] > 0:  # Only return documents with positive scores
                chunk = self.documents[idx]
                result = {
                    "id": chunk["id"],
                    "doc_id": chunk.get("doc_id", chunk["id"]),
                    "text": chunk["text"],
                    "start_idx": chunk["start_idx"],
                    "end_idx": chunk["end_idx"],
                    "word_count": chunk["word_count"],
                }
                results.append(result)
                scores.append(doc_scores[idx])

        if return_scores:
            return results, scores
        else:
            return results

    def search_by_document(
        self, query: str, top_k: int = 5, return_scores: bool = False
    ) -> Union[List[Dict[str, Any]], Tuple[List[Dict[str, Any]], List[float]]]:
        """
        Search for relevant documents, grouping chunks by original document.

        Args:
            query: Search query
            top_k: Number of top results to return
            return_scores: Whether to return relevance scores

        Returns:
            List of results or tuple of (results, scores)
        """
        if not self.documents or not self.bm25:
            return [] if not return_scores else ([], [])

        # Get chunk-level results
        chunk_results, chunk_scores = self.search(query, top_k * 2, return_scores=True)

        # Group by document
        doc_scores = {}
        doc_chunks = {}

        for chunk, score in zip(chunk_results, chunk_scores):
            doc_id = chunk["doc_id"]

            if doc_id not in doc_scores:
                doc_scores[doc_id] = 0
                doc_chunks[doc_id] = []

            doc_scores[doc_id] += score
            doc_chunks[doc_id].append(chunk)

        # Sort documents by total score
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[
            :top_k
        ]

        # Prepare results
        results = []
        scores = []

        for doc_id, total_score in sorted_docs:
            if total_score > 0:
                # Combine chunks from the same document
                chunks = doc_chunks[doc_id]
                combined_text = " ".join([chunk["text"] for chunk in chunks])

                result = {
                    "id": doc_id,
                    "text": combined_text,
                    "chunks": chunks,
                    "chunk_count": len(chunks),
                    "total_word_count": sum(chunk["word_count"] for chunk in chunks),
                }
                results.append(result)
                scores.append(total_score)

        if return_scores:
            return results, scores
        else:
            return results

    def get_document_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the document collection.

        Returns:
            Dictionary with document statistics
        """
        if not self.documents:
            return {"total_documents": 0, "total_chunks": 0, "total_words": 0}

        total_words = sum(chunk["word_count"] for chunk in self.documents)
        unique_docs = len(set(chunk["doc_id"] for chunk in self.documents))

        return {
            "total_documents": unique_docs,
            "total_chunks": len(self.documents),
            "total_words": total_words,
            "average_words_per_chunk": total_words / len(self.documents),
            "average_chunks_per_document": len(self.documents) / unique_docs,
        }

    def save_index(self, filepath: str) -> None:
        """
        Save the BM25 index to file.

        Args:
            filepath: Path to save the index
        """
        if not self.bm25:
            raise ValueError("No index to save. Add documents first.")

        index_data = {
            "documents": self.documents,
            "doc_ids": self.doc_ids,
            "tokenized_docs": self.tokenized_docs,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "k1": self.k1,
            "b": self.b,
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(index_data, f, ensure_ascii=False, indent=2)

    def load_index(self, filepath: str) -> None:
        """
        Load the BM25 index from file.

        Args:
            filepath: Path to load the index from
        """
        with open(filepath, "r", encoding="utf-8") as f:
            index_data = json.load(f)

        self.documents = index_data["documents"]
        self.doc_ids = index_data["doc_ids"]
        self.tokenized_docs = index_data["tokenized_docs"]
        self.chunk_size = index_data["chunk_size"]
        self.chunk_overlap = index_data["chunk_overlap"]
        self.k1 = index_data["k1"]
        self.b = index_data["b"]

        # Recreate BM25 index
        self.bm25 = BM25Okapi(self.tokenized_docs, k1=self.k1, b=self.b)

    def clear(self) -> None:
        """Clear all documents and reset the index."""
        self.documents = []
        self.doc_ids = []
        self.bm25 = None
        self.tokenized_docs = []
