"""RECOMP (Retrieve, Compress, Prepend) pipeline implementation."""

from typing import List, Dict, Any, Optional, Union, Tuple
import json
import time
from .models.embedder import Embedder
from .models.llm import LanguageModel
from .retrieval.bm25_retriever import BM25Retriever
from .compression.extractive_compressor import ExtractiveCompressor
from .compression.abstractive_compressor import AbstractiveCompressor


class RECOMP:
    """RECOMP pipeline for retrieval-augmented language models with compression."""

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        llm: Optional[LanguageModel] = None,
        retriever: Optional[BM25Retriever] = None,
        compressor_type: str = "extractive",
        **compressor_kwargs,
    ):
        """
        Initialize RECOMP pipeline.

        Args:
            embedder: Embedding model
            llm: Language model
            retriever: Document retriever
            compressor_type: Type of compressor ("extractive" or "abstractive")
            compressor_kwargs: Additional arguments for compressor
        """
        self.embedder = embedder or Embedder()
        self.llm = llm or LanguageModel()
        self.retriever = retriever or BM25Retriever()

        # Initialize compressor based on type
        if compressor_type == "extractive":
            self.compressor = ExtractiveCompressor(
                embedder=self.embedder, llm=self.llm, **compressor_kwargs
            )
        elif compressor_type == "abstractive":
            self.compressor = AbstractiveCompressor(llm=self.llm, **compressor_kwargs)
        else:
            raise ValueError(f"Unknown compressor type: {compressor_type}")

        self.compressor_type = compressor_type
        self.documents = []

    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """
        Add documents to the retriever.

        Args:
            documents: List of documents with 'id' and 'text' keys
        """
        self.retriever.add_documents(documents)
        self.documents.extend(documents)

    def retrieve_documents(
        self, query: str, top_k: int = 5, return_scores: bool = False
    ) -> Union[List[Dict[str, Any]], Tuple[List[Dict[str, Any]], List[float]]]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: Search query
            top_k: Number of documents to retrieve
            return_scores: Whether to return relevance scores

        Returns:
            Retrieved documents or tuple of (documents, scores)
        """
        return self.retriever.search_by_document(query, top_k, return_scores)

    def compress_documents(
        self, documents: List[Dict[str, Any]], query: str, evaluate: bool = False
    ) -> Union[str, Dict[str, Any]]:
        """
        Compress retrieved documents.

        Args:
            documents: List of documents to compress
            query: User query
            evaluate: Whether to evaluate compression quality

        Returns:
            Compressed text or dictionary with compressed text and evaluation
        """
        if not documents:
            if evaluate:
                return {
                    "compressed_text": "",
                    "evaluation": {"quality_score": 0.0, "issues": ["No documents"]},
                }
            else:
                return ""

        # Extract text from documents
        doc_texts = [doc["text"] for doc in documents]

        # Compress documents
        if evaluate:
            result = self.compressor.compress(doc_texts, query, evaluate=True)
            return result
        else:
            return self.compressor.compress(doc_texts, query)

    def generate_response(
        self,
        query: str,
        context: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Generate response using language model with context.

        Args:
            query: User query
            context: Context to use for generation
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            Generated response
        """
        return self.llm.generate_with_context(
            context=context,
            query=query,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def process(
        self,
        query: str,
        top_k: int = 5,
        compress: bool = True,
        evaluate: bool = False,
        return_pipeline_info: bool = False,
    ) -> Union[str, Dict[str, Any]]:
        """
        Process a query through the full RECOMP pipeline.

        Args:
            query: User query
            top_k: Number of documents to retrieve
            compress: Whether to compress retrieved documents
            evaluate: Whether to evaluate compression quality
            return_pipeline_info: Whether to return pipeline information

        Returns:
            Response or dictionary with response and pipeline information
        """
        start_time = time.time()

        # Step 1: Retrieve documents
        retrieve_start = time.time()
        retrieved_docs, retrieve_scores = self.retriever.search_by_document(
            query, top_k, return_scores=True
        )
        retrieve_time = time.time() - retrieve_start

        if not retrieved_docs:
            response = "No relevant documents found for your query."

            if return_pipeline_info:
                return {
                    "response": response,
                    "pipeline_info": {
                        "retrieval_time": retrieve_time,
                        "retrieved_documents": 0,
                        "compression_time": 0,
                        "generation_time": 0,
                        "total_time": time.time() - start_time,
                        "compressor_type": self.compressor_type,
                    },
                }
            else:
                return response

        # Step 2: Compress documents (if enabled)
        compression_time = 0
        compressed_context = ""

        if compress:
            compress_start = time.time()
            compression_result = self.compress_documents(
                retrieved_docs, query, evaluate
            )

            if evaluate:
                if (
                    isinstance(compression_result, dict)
                    and "compressed_text" in compression_result
                ):
                    compressed_context = compression_result["compressed_text"]
                    compression_evaluation = compression_result.get("evaluation", None)
                elif (
                    isinstance(compression_result, dict)
                    and "summary" in compression_result
                ):
                    compressed_context = compression_result["summary"]
                    compression_evaluation = compression_result.get("evaluation", None)
                else:
                    compressed_context = compression_result
                    compression_evaluation = None
            else:
                compressed_context = compression_result

            compression_time = time.time() - compress_start
        else:
            # Use original documents as context
            compressed_context = "\n\n".join([doc["text"] for doc in retrieved_docs])

        # Step 3: Generate response
        generation_start = time.time()
        response = self.generate_response(query, compressed_context)
        generation_time = time.time() - generation_start

        total_time = time.time() - start_time

        # Prepare result
        if return_pipeline_info or evaluate:
            result = {
                "response": response,
                "pipeline_info": {
                    "retrieval_time": retrieve_time,
                    "retrieved_documents": len(retrieved_docs),
                    "compression_time": compression_time,
                    "generation_time": generation_time,
                    "total_time": total_time,
                    "compressor_type": self.compressor_type,
                },
            }

            if evaluate:
                result["compression_evaluation"] = compression_evaluation

            if return_pipeline_info:
                # Add retrieved documents info
                result["retrieved_documents_info"] = [
                    {
                        "id": doc["id"],
                        "word_count": doc.get("total_word_count", 0),
                        "chunks": doc.get("chunk_count", 0),
                    }
                    for doc in retrieved_docs
                ]

                # Add compression info
                if compress:
                    original_words = sum(
                        doc.get("total_word_count", 0) for doc in retrieved_docs
                    )
                    compressed_words = len(compressed_context.split())
                    compression_ratio = (
                        compressed_words / original_words if original_words > 0 else 0
                    )

                    result["compression_info"] = {
                        "original_words": original_words,
                        "compressed_words": compressed_words,
                        "compression_ratio": compression_ratio,
                        "compression_percentage": (1 - compression_ratio) * 100,
                    }

            return result
        else:
            return response

    def get_pipeline_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the pipeline.

        Returns:
            Dictionary with pipeline statistics
        """
        doc_stats = self.retriever.get_document_stats()

        return {
            "documents": doc_stats,
            "compressor_type": self.compressor_type,
            "models": {
                "embedder": self.embedder.model_name,
                "llm": self.llm.model_name,
            },
        }

    def save_pipeline(self, filepath: str) -> None:
        """
        Save pipeline configuration and index.

        Args:
            filepath: Path to save the pipeline
        """
        pipeline_data = {
            "compressor_type": self.compressor_type,
            "embedder_model": self.embedder.model_name,
            "llm_model": self.llm.model_name,
            "retriever_config": {
                "chunk_size": self.retriever.chunk_size,
                "chunk_overlap": self.retriever.chunk_overlap,
                "k1": self.retriever.k1,
                "b": self.retriever.b,
            },
        }

        # Save pipeline config
        with open(f"{filepath}_config.json", "w", encoding="utf-8") as f:
            json.dump(pipeline_data, f, indent=2)

        # Save retriever index
        self.retriever.save_index(f"{filepath}_index.json")

    def load_pipeline(self, filepath: str) -> None:
        """
        Load pipeline configuration and index.

        Args:
            filepath: Path to load the pipeline from
        """
        # Load pipeline config
        with open(f"{filepath}_config.json", "r", encoding="utf-8") as f:
            pipeline_data = json.load(f)

        # Update compressor type
        self.compressor_type = pipeline_data["compressor_type"]

        # Reinitialize compressor
        if self.compressor_type == "extractive":
            self.compressor = ExtractiveCompressor(embedder=self.embedder, llm=self.llm)
        elif self.compressor_type == "abstractive":
            self.compressor = AbstractiveCompressor(llm=self.llm)

        # Load retriever index
        self.retriever.load_index(f"{filepath}_index.json")

    def set_compressor_type(self, compressor_type: str, **kwargs) -> None:
        """
        Change the compressor type.

        Args:
            compressor_type: Type of compressor ("extractive" or "abstractive")
            kwargs: Additional arguments for compressor
        """
        if compressor_type == "extractive":
            self.compressor = ExtractiveCompressor(
                embedder=self.embedder, llm=self.llm, **kwargs
            )
        elif compressor_type == "abstractive":
            self.compressor = AbstractiveCompressor(llm=self.llm, **kwargs)
        else:
            raise ValueError(f"Unknown compressor type: {compressor_type}")

        self.compressor_type = compressor_type

    def download_models(self) -> None:
        """Download required models."""
        print("Downloading models...")
        self.embedder.download_model()
        self.llm.download_model()
        print("Models downloaded successfully.")
