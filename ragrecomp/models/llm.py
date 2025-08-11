"""Language model using Ollama with OpenAI-compatible API for text generation."""

from typing import List, Dict, Any, Optional, Union
import json
from .ollama_client import OllamaClient


class LanguageModel:
    """Language model using Ollama with OpenAI-compatible API for text generation."""

    def __init__(
        self,
        model_name: str = "qwen3:latest",
        ollama_url: str = "http://localhost:11434",
    ):
        """
        Initialize language model.

        Args:
            model_name: Name of the language model
            ollama_url: URL for Ollama API
        """
        self.model_name = model_name
        self.client = OllamaClient(base_url=ollama_url)

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stream: bool = False,
    ) -> str:
        """
        Generate text from prompt using OpenAI-compatible API.

        Args:
            prompt: Input prompt
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response

        Returns:
            Generated text
        """
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        try:
            response = self.client.chat_completion(
                model=self.model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=stream,
            )

            if stream:
                # For streaming, we need to handle it differently
                return self._extract_content_from_stream(response)
            else:
                return response["data"]["choices"][0]["message"]["content"]

        except Exception as e:
            print(f"Error generating text: {e}")
            return ""

    def generate_with_context(
        self,
        context: str,
        query: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Generate text with context prepended.

        Args:
            context: Context to prepend to the query
            query: User query
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text
        """
        full_prompt = f"""Context: {context}

Question: {query}

Please provide a comprehensive answer based on the context provided above."""

        return self.generate(
            prompt=full_prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def summarize(
        self,
        documents: List[str],
        query: str,
        max_summary_length: int = 200,
        temperature: float = 0.3,
    ) -> str:
        """
        Generate a summary of documents focused on the query using OpenAI-compatible API.

        Args:
            documents: List of documents to summarize
            query: Query to focus the summary
            max_summary_length: Maximum length of the summary
            temperature: Sampling temperature

        Returns:
            Summary text
        """
        # Combine documents
        combined_docs = "\n\n".join(documents)

        prompt = f"""Based on the following documents, provide a concise summary (maximum {max_summary_length} words) that focuses on answering the question: "{query}"

Documents:
{combined_docs}

Summary:"""

        return self.generate(
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_summary_length * 2,  # Rough estimate
        )

    def should_compress(
        self, documents: List[str], query: str, threshold: float = 0.1
    ) -> bool:
        """
        Determine if documents should be compressed based on relevance.

        Args:
            documents: List of documents to evaluate
            query: User query
            threshold: Relevance threshold

        Returns:
            True if documents should be compressed, False otherwise
        """
        if not documents:
            return False

        # Simple heuristic: if documents are very long, compress them
        total_length = sum(len(doc.split()) for doc in documents)

        if total_length > 500:  # More than 500 words
            return True

        # Check if query is related to documents (simple keyword matching)
        query_words = set(query.lower().split())
        doc_words = set()

        for doc in documents:
            doc_words.update(doc.lower().split())

        overlap = len(query_words.intersection(doc_words))
        relevance_ratio = overlap / len(query_words) if query_words else 0

        return relevance_ratio > threshold

    def _extract_content_from_stream(self, response: Dict[str, Any]) -> str:
        """Extract content from streaming response."""
        # This is a simplified version - in practice, you'd want to handle streaming properly
        content = ""
        if (
            "data" in response
            and "choices" in response["data"]
            and len(response["data"]["choices"]) > 0
        ):
            content = response["data"]["choices"][0]["message"]["content"]
        return content

    def download_model(self) -> None:
        """Download the language model if not available."""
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

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model using OpenAI-compatible API."""
        try:
            response = self.client.get_model(self.model_name)
            if response["success"]:
                model_info = response["data"]
                return {
                    "name": model_info["id"],
                    "created": model_info["created"],
                    "object": model_info["object"],
                    "owned_by": model_info["owned_by"],
                }
            else:
                return {"error": response["error"]}
        except Exception as e:
            return {"error": str(e)}
