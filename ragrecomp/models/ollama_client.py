"""Ollama client wrapper for OpenAI-compatible API."""

import os
from typing import Dict, Any, Optional, List, Union
from openai import OpenAI


class OllamaClient:
    """Client wrapper for Ollama using the official OpenAI-compatible API."""

    def __init__(
        self, base_url: str = "http://localhost:11434", api_key: str = "ollama"
    ):
        """
        Initialize Ollama client.

        Args:
            base_url: Base URL for Ollama API
            api_key: API key (required by OpenAI client but ignored by Ollama)
        """
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.client = OpenAI(base_url=f"{self.base_url}/v1/", api_key=self.api_key)

    def chat_completion(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Create chat completion using OpenAI client.

        Args:
            model: Model name
            messages: List of messages
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            stream: Whether to stream response
            **kwargs: Additional arguments

        Returns:
            Response dictionary
        """
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=stream,
                **kwargs,
            )

            if stream:
                # Handle streaming response
                return {"stream": True, "response": response}
            else:
                return {
                    "success": True,
                    "data": {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": response.choices[0].message.content,
                                },
                                "finish_reason": response.choices[0].finish_reason,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": getattr(
                                response.usage, "prompt_tokens", 0
                            ),
                            "completion_tokens": getattr(
                                response.usage, "completion_tokens", 0
                            ),
                            "total_tokens": getattr(response.usage, "total_tokens", 0),
                        },
                    },
                }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def completion(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Create completion using OpenAI client.

        Args:
            model: Model name
            prompt: Prompt text
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            stream: Whether to stream response
            **kwargs: Additional arguments

        Returns:
            Response dictionary
        """
        try:
            response = self.client.completions.create(
                model=model,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=stream,
                **kwargs,
            )

            if stream:
                # Handle streaming response
                return {"stream": True, "response": response}
            else:
                return {
                    "success": True,
                    "data": {
                        "choices": [
                            {
                                "text": response.choices[0].text,
                                "finish_reason": response.choices[0].finish_reason,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": getattr(
                                response.usage, "prompt_tokens", 0
                            ),
                            "completion_tokens": getattr(
                                response.usage, "completion_tokens", 0
                            ),
                            "total_tokens": getattr(response.usage, "total_tokens", 0),
                        },
                    },
                }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def create_embedding(
        self, model: str, input: Union[str, List[str]]
    ) -> Dict[str, Any]:
        """
        Create embeddings using OpenAI client.

        Args:
            model: Model name
            input: Input text(s)

        Returns:
            Response dictionary
        """
        try:
            # Ollama uses a different endpoint for embeddings
            if not self.base_url.endswith("/v1"):
                # Use direct Ollama API for embeddings
                import requests

                if isinstance(input, str):
                    input = [input]

                embeddings = []
                for text in input:
                    response = requests.post(
                        f"{self.base_url}/api/embeddings",
                        json={"model": model, "prompt": text},
                    )
                    if response.status_code == 200:
                        embeddings.append(response.json()["embedding"])
                    else:
                        raise Exception(f"Failed to create embedding: {response.text}")

                return {
                    "success": True,
                    "data": {
                        "embeddings": embeddings,
                        "usage": {"prompt_tokens": len(input)},
                    },
                }
            else:
                # Use OpenAI-compatible API
                response = self.client.embeddings.create(model=model, input=input)
                return {
                    "success": True,
                    "data": {
                        "embeddings": [data.embedding for data in response.data],
                        "usage": {
                            "prompt_tokens": getattr(response.usage, "prompt_tokens", 0)
                        },
                    },
                }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def list_models(self) -> Dict[str, Any]:
        """
        List available models using OpenAI client.

        Returns:
            Response dictionary
        """
        try:
            # Ollama uses a different endpoint for listing models
            if not self.base_url.endswith("/v1"):
                import requests

                response = requests.get(f"{self.base_url}/api/tags")
                if response.status_code == 200:
                    models = []
                    for model in response.json()["models"]:
                        models.append(
                            {
                                "id": model["name"],
                                "created": 0,
                                "object": "model",
                                "owned_by": "ollama",
                            }
                        )
                    return {"success": True, "data": {"object": "list", "data": models}}
                else:
                    raise Exception(f"Failed to list models: {response.text}")
            else:
                # Use OpenAI-compatible API
                response = self.client.models.list()
                models = []
                for model in response.data:
                    models.append(
                        {
                            "id": model.id,
                            "created": model.created,
                            "object": model.object,
                            "owned_by": model.owned_by,
                        }
                    )
                return {"success": True, "data": {"object": "list", "data": models}}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_model(self, model_id: str) -> Dict[str, Any]:
        """
        Get model information using OpenAI client.

        Args:
            model_id: Model ID

        Returns:
            Response dictionary
        """
        try:
            # Ollama doesn't support individual model retrieval
            if not self.base_url.endswith("/v1"):
                # Check if model exists in list
                models_response = self.list_models()
                if models_response["success"]:
                    for model in models_response["data"]["data"]:
                        if model["id"] == model_id:
                            return {
                                "success": True,
                                "data": model,
                            }
                    return {"success": False, "error": f"Model {model_id} not found"}
                else:
                    return models_response
            else:
                # Use OpenAI-compatible API
                response = self.client.models.retrieve(model_id)
                return {
                    "success": True,
                    "data": {
                        "id": response.id,
                        "created": response.created,
                        "object": response.object,
                        "owned_by": response.owned_by,
                    },
                }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def is_available(self) -> bool:
        """
        Check if Ollama is available.

        Returns:
            True if available
        """
        try:
            # Use Ollama's health check endpoint
            if not self.base_url.endswith("/v1"):
                import requests

                response = requests.get(f"{self.base_url}/api/tags")
                return response.status_code == 200
            else:
                response = self.client.models.list()
                return True
        except Exception:
            return False

    def get_health(self) -> Dict[str, Any]:
        """
        Get health status.

        Returns:
            Health status dictionary
        """
        try:
            # Use Ollama's health check endpoint
            if not self.base_url.endswith("/v1"):
                import requests

                response = requests.get(f"{self.base_url}/api/tags")
                if response.status_code == 200:
                    models = response.json()["models"]
                    return {
                        "status": "healthy",
                        "available": True,
                        "models": len(models),
                        "model_names": [model["name"] for model in models],
                    }
                else:
                    raise Exception(f"Health check failed: {response.text}")
            else:
                response = self.client.models.list()
                return {
                    "status": "healthy",
                    "available": True,
                    "models": len(response.data) if hasattr(response, "data") else 0,
                }
        except Exception as e:
            return {"status": "unhealthy", "available": False, "error": str(e)}
