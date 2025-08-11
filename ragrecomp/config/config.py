"""Configuration management for RECOMP."""

import os
import json
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class EmbedderConfig:
    """Configuration for embedding model."""

    model_name: str = "bge-m3:latest"
    ollama_url: str = "http://localhost:11434"
    dimension: int = 1024
    batch_size: int = 32


@dataclass
class LLMConfig:
    """Configuration for language model."""

    model_name: str = "qwen3:latest"
    ollama_url: str = "http://localhost:11434"
    temperature: float = 0.7
    max_tokens: Optional[int] = None


@dataclass
class RetrieverConfig:
    """Configuration for document retriever."""

    chunk_size: int = 100
    chunk_overlap: int = 10
    k1: float = 1.2
    b: float = 0.75
    top_k: int = 5


@dataclass
class ExtractiveCompressorConfig:
    """Configuration for extractive compressor."""

    top_n: int = 3
    similarity_threshold: float = 0.3
    min_sentence_length: int = 10
    use_llm_scoring: bool = False


@dataclass
class AbstractiveCompressorConfig:
    """Configuration for abstractive compressor."""

    max_summary_length: int = 200
    min_summary_length: int = 20
    temperature: float = 0.3
    relevance_threshold: float = 0.1


@dataclass
class PipelineConfig:
    """Configuration for RECOMP pipeline."""

    compressor_type: str = "extractive"
    compress: bool = True
    evaluate: bool = False
    return_pipeline_info: bool = False
    system_prompt: Optional[str] = None


@dataclass
class RECOMPConfig:
    """Main configuration for RECOMP."""

    embedder: EmbedderConfig
    llm: LLMConfig
    retriever: RetrieverConfig
    extractive_compressor: ExtractiveCompressorConfig
    abstractive_compressor: AbstractiveCompressorConfig
    pipeline: PipelineConfig

    @classmethod
    def default(cls) -> "RECOMPConfig":
        """Create default configuration."""
        return cls(
            embedder=EmbedderConfig(),
            llm=LLMConfig(),
            retriever=RetrieverConfig(),
            extractive_compressor=ExtractiveCompressorConfig(),
            abstractive_compressor=AbstractiveCompressorConfig(),
            pipeline=PipelineConfig(),
        )

    @classmethod
    def from_file(cls, filepath: str) -> "RECOMPConfig":
        """Load configuration from file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        return cls(
            embedder=EmbedderConfig(**data.get("embedder", {})),
            llm=LLMConfig(**data.get("llm", {})),
            retriever=RetrieverConfig(**data.get("retriever", {})),
            extractive_compressor=ExtractiveCompressorConfig(
                **data.get("extractive_compressor", {})
            ),
            abstractive_compressor=AbstractiveCompressorConfig(
                **data.get("abstractive_compressor", {})
            ),
            pipeline=PipelineConfig(**data.get("pipeline", {})),
        )

    def to_file(self, filepath: str) -> None:
        """Save configuration to file."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)

    def update_from_env(self) -> None:
        """Update configuration from environment variables."""
        # Embedder config
        if os.getenv("EMBEDDER_MODEL"):
            self.embedder.model_name = os.getenv("EMBEDDER_MODEL")
        if os.getenv("OLLAMA_URL"):
            self.embedder.ollama_url = os.getenv("OLLAMA_URL")

        # LLM config
        if os.getenv("LLM_MODEL"):
            self.llm.model_name = os.getenv("LLM_MODEL")
        if os.getenv("OLLAMA_URL"):
            self.llm.ollama_url = os.getenv("OLLAMA_URL")
        if os.getenv("LLM_TEMPERATURE"):
            self.llm.temperature = float(os.getenv("LLM_TEMPERATURE"))

        # Retriever config
        if os.getenv("RETRIEVER_TOP_K"):
            self.retriever.top_k = int(os.getenv("RETRIEVER_TOP_K"))

        # Pipeline config
        if os.getenv("COMPRESSOR_TYPE"):
            self.pipeline.compressor_type = os.getenv("COMPRESSOR_TYPE")
        if os.getenv("COMPRESS"):
            self.pipeline.compress = os.getenv("COMPRESS").lower() == "true"


class ConfigManager:
    """Manager for RECOMP configuration."""

    def __init__(self, config_dir: Optional[str] = None):
        """
        Initialize configuration manager.

        Args:
            config_dir: Directory for configuration files
        """
        self.config_dir = Path(config_dir) if config_dir else Path.home() / ".ragrecomp"
        self.config_dir.mkdir(exist_ok=True)

        self.config_file = self.config_dir / "config.json"
        self.default_config = RECOMPConfig.default()

        # Load existing config or create default
        if self.config_file.exists():
            self.config = RECOMPConfig.from_file(str(self.config_file))
        else:
            self.config = self.default_config
            self.save_config()

    def save_config(self) -> None:
        """Save current configuration to file."""
        self.config.to_file(str(self.config_file))

    def get_config(self) -> RECOMPConfig:
        """Get current configuration."""
        return self.config

    def update_config(self, **kwargs) -> None:
        """
        Update configuration with new values.

        Args:
            **kwargs: Configuration values to update
        """
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)

        self.save_config()

    def update_from_env(self) -> None:
        """Update configuration from environment variables."""
        self.config.update_from_env()
        self.save_config()

    def reset_config(self) -> None:
        """Reset configuration to default values."""
        self.config = self.default_config
        self.save_config()

    def get_config_path(self) -> str:
        """Get path to configuration file."""
        return str(self.config_file)

    def export_config(self, filepath: str) -> None:
        """Export configuration to a specific file."""
        self.config.to_file(filepath)

    def import_config(self, filepath: str) -> None:
        """Import configuration from a specific file."""
        imported_config = RECOMPConfig.from_file(filepath)
        self.config = imported_config
        self.save_config()

    def validate_config(self) -> bool:
        """
        Validate configuration.

        Returns:
            True if configuration is valid
        """
        try:
            # Check required fields
            if not self.config.embedder.model_name:
                raise ValueError("Embedder model name is required")

            if not self.config.llm.model_name:
                raise ValueError("LLM model name is required")

            # Check compressor type
            if self.config.pipeline.compressor_type not in [
                "extractive",
                "abstractive",
            ]:
                raise ValueError(
                    "Compressor type must be 'extractive' or 'abstractive'"
                )

            # Check URL format
            if not self.config.embedder.ollama_url.startswith("http"):
                raise ValueError("Ollama URL must start with http:// or https://")

            if not self.config.llm.ollama_url.startswith("http"):
                raise ValueError("Ollama URL must start with http:// or https://")

            # Check temperature range
            if not 0 <= self.config.llm.temperature <= 2:
                raise ValueError("LLM temperature must be between 0 and 2")

            # Check similarity threshold
            if not 0 <= self.config.extractive_compressor.similarity_threshold <= 1:
                raise ValueError("Similarity threshold must be between 0 and 1")

            return True

        except Exception as e:
            print(f"Configuration validation error: {e}")
            return False

    def get_env_template(self) -> str:
        """Get environment variable template."""
        template = """# RECOMP Environment Configuration

# Embedder Configuration
EMBEDDER_MODEL=bge-m3:latest
OLLAMA_URL=http://localhost:11434

# LLM Configuration  
LLM_MODEL=qwen3:latest
OLLAMA_URL=http://localhost:11434
LLM_TEMPERATURE=0.7

# Retriever Configuration
RETRIEVER_TOP_K=5

# Pipeline Configuration
COMPRESSOR_TYPE=extractive
COMPRESS=true
"""
        return template

    def save_env_template(self, filename: str = ".env.template") -> None:
        """Save environment variable template to file."""
        template_path = self.config_dir / filename
        with open(template_path, "w", encoding="utf-8") as f:
            f.write(self.get_env_template())

        print(f"Environment template saved to: {template_path}")


# Global configuration instance
config_manager = ConfigManager()
config = config_manager.get_config()
