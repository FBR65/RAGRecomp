"""Embedding model using Ollama with OpenAI-compatible API."""

from typing import List, Dict, Any, Optional
import numpy as np
from .ollama_client import OllamaClient


class Embedder:
    """Sentence embedding model using Ollama with OpenAI-compatible API."""

    def __init__(
        self,
        model_name: str = "bge-m3:latest",
        ollama_url: str = "http://localhost:11434",
    ):
        """
        Initialize embedder.

        Args:
            model_name: Name of the embedding model
            ollama_url: URL for Ollama API
        """
        self.model_name = model_name
        self.client = OllamaClient(base_url=ollama_url)
        self.dimension = self._get_model_dimension()

    def _get_model_dimension(self) -> int:
        """Get the embedding dimension for the model."""
        # For BGE-M3, the dimension is 1024
        if "bge-m3" in self.model_name.lower():
            return 1024
        elif "bge-large" in self.model_name.lower():
            return 1024
        elif "bge-base" in self.model_name.lower():
            return 768
        else:
            # Default dimension, will be updated on first embedding
            return 768

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Encode texts to embeddings using OpenAI-compatible API.

        Args:
            texts: List of texts to encode
            batch_size: Batch size for processing

        Returns:
            numpy array of embeddings
        """
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]

            # Use OpenAI-compatible API for batch embedding
            response = self.client.create_embedding(self.model_name, batch_texts)

            if response["success"]:
                batch_embeddings = response["data"]["embeddings"]
                all_embeddings.extend(batch_embeddings)

                # Update dimension if this is the first successful encoding
                if (
                    len(all_embeddings) == len(batch_texts)
                    and len(batch_embeddings[0]) != self.dimension
                ):
                    self.dimension = len(batch_embeddings[0])
            else:
                # Use zero embedding as fallback
                print(f"Warning: Failed to encode batch: {response['error']}")
                for _ in range(len(batch_texts)):
                    all_embeddings.append([0.0] * self.dimension)

        return np.array(all_embeddings)

    def encode_single(self, text: str) -> List[float]:
        """
        Encode a single text to embedding using OpenAI-compatible API.

        Args:
            text: Text to encode

        Returns:
            List of embedding values
        """
        response = self.client.create_embedding(self.model_name, text)
        if response["success"]:
            return response["data"]["embeddings"][0]
        else:
            raise Exception(f"Failed to create embedding: {response['error']}")

    def similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """
        Calculate cosine similarity between two embeddings.

        Args:
            embedding1: First embedding
            embedding2: Second embedding

        Returns:
            Cosine similarity score
        """
        try:
            emb1 = np.array(embedding1)
            emb2 = np.array(embedding2)

            # Normalize embeddings
            emb1_norm = emb1 / np.linalg.norm(emb1)
            emb2_norm = emb2 / np.linalg.norm(emb2)

            # Calculate cosine similarity
            similarity = np.dot(emb1_norm, emb2_norm)
            return float(similarity)

        except Exception as e:
            print(f"Error calculating similarity: {e}")
            return 0.0

    def batch_similarity(
        self, query_embedding: List[float], document_embeddings: List[List[float]]
    ) -> List[float]:
        """
        Calculate similarity between query and multiple document embeddings.

        Args:
            query_embedding: Query embedding
            document_embeddings: List of document embeddings

        Returns:
            List of similarity scores
        """
        similarities = []
        query_emb = np.array(query_embedding)

        for doc_emb in document_embeddings:
            try:
                doc_emb_array = np.array(doc_emb)

                # Normalize embeddings
                query_norm = query_emb / np.linalg.norm(query_emb)
                doc_norm = doc_emb_array / np.linalg.norm(doc_emb_array)

                # Calculate cosine similarity
                similarity = np.dot(query_norm, doc_norm)
                similarities.append(float(similarity))

            except Exception as e:
                print(f"Error calculating similarity: {e}")
                similarities.append(0.0)

        return similarities

    def download_model(self) -> None:
        """Download the embedding model if not available."""
        try:
            response = self.client.list_models()
            if response["success"]:
                model_names = [model["id"] for model in response["data"]["data"]]

                if self.model_name not in model_names:
                    print(
                        f"Model {self.model_name} not found. Please download it using:"
                    )
                    print(f"ollama pull {self.model_name}")
                else:
                    print(f"Model {self.model_name} is available")
            else:
                print(f"Error checking models: {response['error']}")
                raise Exception(f"Failed to list models: {response['error']}")

        except Exception as e:
            print(f"Error checking model availability: {e}")
            raise
