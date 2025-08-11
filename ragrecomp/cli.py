"""Command line interface for RECOMP."""

import argparse
import sys
import json
from typing import List, Dict, Any
from pathlib import Path

from .recomp_pipeline import RECOMP
from .config.config import ConfigManager, RECOMPConfig


def create_sample_documents() -> List[Dict[str, Any]]:
    """Create sample documents for demonstration."""
    return [
        {
            "id": "doc1",
            "text": """The Nobel Prize in Physics is a yearly award given by the Royal Swedish Academy of Sciences for those who have made the most outstanding contributions for mankind in the field of physics. It is one of the five Nobel Prizes established by the will of Alfred Nobel in 1895 and awarded since 1901. The first Nobel Prize in Physics was awarded to physicist Wilhelm Röntgen in recognition of the extraordinary services he rendered by the discovery of the remarkable rays (or x-rays). This award is administered by the Nobel Foundation and widely regarded as the most prestigious award that a scientist can receive in physics. It is presented at an annual ceremony on 10 December, the anniversary of Nobel's death.""",
        },
        {
            "id": "doc2",
            "text": """Marie Curie was a Polish and naturalized-French physicist and chemist who conducted pioneering research on radioactivity. She was the first woman to win a Nobel Prize, the first person and only woman to win the Nobel Prize twice, and the only person to win the Nobel Prize in two scientific fields. She shared the 1903 Nobel Prize in Physics with her husband Pierre Curie and physicist Henri Becquerel. She won the 1911 Nobel Prize in Chemistry. Her achievements included the development of the theory of radioactivity, techniques for isolating radioactive isotopes, and the discovery of two elements, polonium and radium.""",
        },
        {
            "id": "doc3",
            "text": """Albert Einstein was a German-born theoretical physicist who is widely held to be one of the greatest and most influential scientists of all time. Best known for developing the theory of relativity, Einstein also made important contributions to quantum mechanics, and was thus a central figure in the revolutionary reshaping of the scientific understanding of nature that modern physics accomplished in the first decades of the twentieth century. His mass–energy equivalence formula E = mc², which arises from relativity theory, has been called 'the world's most famous equation'.""",
        },
    ]


def setup_recomp_pipeline(config: RECOMPConfig) -> RECOMP:
    """Setup RECOMP pipeline with configuration."""
    # Initialize components
    embedder = None
    llm = None

    try:
        from .models.embedder import Embedder

        embedder = Embedder(
            model_name=config.embedder.model_name, ollama_url=config.embedder.ollama_url
        )
        # Check if embedder is available
        if not embedder.is_available():
            print(f"Warning: Embedder {config.embedder.model_name} is not available")
        else:
            print(f"✓ Embedder {config.embedder.model_name} is available")
    except Exception as e:
        print(f"Warning: Could not initialize embedder: {e}")

    try:
        from .models.llm import LanguageModel

        llm = LanguageModel(
            model_name=config.llm.model_name, ollama_url=config.llm.ollama_url
        )
        # Check if LLM is available
        if not llm.is_available():
            print(f"Warning: LLM {config.llm.model_name} is not available")
        else:
            print(f"✓ LLM {config.llm.model_name} is available")
    except Exception as e:
        print(f"Warning: Could not initialize LLM: {e}")

    # Initialize pipeline
    pipeline = RECOMP(
        embedder=embedder,
        llm=llm,
        compressor_type=config.pipeline.compressor_type,
        **config.extractive_compressor.__dict__
        if config.pipeline.compressor_type == "extractive"
        else config.abstractive_compressor.__dict__,
    )

    return pipeline


def cmd_setup(args):
    """Setup command."""
    print("Setting up RECOMP...")

    # Initialize config manager
    config_manager = ConfigManager()

    # Update from environment if requested
    if args.env:
        config_manager.update_from_env()
        print("Configuration updated from environment variables")

    # Validate configuration
    if not config_manager.validate_config():
        print("Warning: Configuration validation failed")

    # Save environment template
    if args.env_template:
        config_manager.save_env_template()
        print("Environment template saved")

    # Download models
    if args.download_models:
        try:
            pipeline = setup_recomp_pipeline(config_manager.get_config())
            pipeline.download_models()
            print("Models downloaded successfully")
        except Exception as e:
            print(f"Error downloading models: {e}")

    print("Setup completed")


def cmd_query(args):
    """Query command."""
    print(f"Query: {args.query}")

    # Initialize config manager
    config_manager = ConfigManager()

    # Update from environment if requested
    if args.env:
        config_manager.update_from_env()

    # Load documents
    documents = []
    if args.document:
        # Load from file
        try:
            with open(args.document, "r", encoding="utf-8") as f:
                if args.document.endswith(".json"):
                    data = json.load(f)
                    if isinstance(data, list):
                        documents = data
                    else:
                        documents = [data]
                else:
                    # Assume text file with one document
                    documents = [{"id": "doc1", "text": f.read()}]
        except Exception as e:
            print(f"Error loading document: {e}")
            return

    elif args.sample:
        # Use sample documents
        documents = create_sample_documents()

    else:
        print("Error: No documents provided. Use --document or --sample")
        return

    # Setup pipeline
    try:
        pipeline = setup_recomp_pipeline(config_manager.get_config())

        # Add documents
        pipeline.add_documents(documents)

        # Process query
        result = pipeline.process(
            query=args.query,
            top_k=args.top_k,
            compress=args.compress,
            evaluate=args.evaluate,
            return_pipeline_info=args.verbose,
        )

        # Output result
        if args.verbose:
            print("\n=== Response ===")
            print(result["response"])

            print("\n=== Pipeline Info ===")
            info = result["pipeline_info"]
            print(f"Retrieved documents: {info['retrieved_documents']}")
            print(f"Compression type: {info['compressor_type']}")
            print(f"Total time: {info['total_time']:.2f}s")
            print(f"Retrieval time: {info['retrieval_time']:.2f}s")
            print(f"Compression time: {info['compression_time']:.2f}s")
            print(f"Generation time: {info['generation_time']:.2f}s")

            if args.evaluate and "compression_evaluation" in result:
                eval_info = result["compression_evaluation"]
                print(f"\n=== Compression Evaluation ===")
                print(f"Quality score: {eval_info['quality_score']:.2f}")
                print(f"Word count: {eval_info['word_count']}")
                if eval_info["issues"]:
                    print(f"Issues: {', '.join(eval_info['issues'])}")

            if "compression_info" in result:
                comp_info = result["compression_info"]
                print(f"\n=== Compression Stats ===")
                print(f"Original words: {comp_info['original_words']}")
                print(f"Compressed words: {comp_info['compressed_words']}")
                print(f"Compression ratio: {comp_info['compression_ratio']:.2%}")
                print(
                    f"Compression percentage: {comp_info['compression_percentage']:.1f}%"
                )
        else:
            print(result)

    except Exception as e:
        print(f"Error processing query: {e}")


def cmd_config(args):
    """Config command."""
    config_manager = ConfigManager()

    if args.show:
        config = config_manager.get_config()
        print("Current configuration:")
        print(json.dumps(config.__dict__, indent=2, default=str))

    elif args.set:
        # Parse key-value pairs
        updates = {}
        for kv in args.set:
            if "=" in kv:
                key, value = kv.split("=", 1)
                # Try to parse as JSON for complex values
                try:
                    parsed_value = json.loads(value)
                    updates[key] = parsed_value
                except json.JSONDecodeError:
                    # Keep as string
                    updates[key] = value

        config_manager.update_config(**updates)
        print(f"Configuration updated: {updates}")

    elif args.reset:
        config_manager.reset_config()
        print("Configuration reset to defaults")

    elif args.validate:
        if config_manager.validate_config():
            print("Configuration is valid")
        else:
            print("Configuration validation failed")

    elif args.path:
        print(f"Configuration file path: {config_manager.get_config_path()}")


def cmd_server(args):
    """Server command."""
    print("Starting RECOMP server...")
    print("Note: This feature is not yet implemented")
    print("Use the Python API instead:")
    print("```python")
    print("from ragrecomp import RECOMP")
    print("pipeline = RECOMP()")
    print("response = pipeline.process('your query')")
    print("```")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="RECOMP - Retrieval-Augmented Language Models with Compression",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Setup with default configuration
  ragrecomp setup
  
  # Query with sample documents
  ragrecomp query --sample "Who won the first Nobel Prize in Physics?"
  
  # Query with custom documents
  ragrecomp query --document documents.json "What is quantum mechanics?"
  
  # Show configuration
  ragrecomp config --show
  
  # Set configuration value
  ragrecomp config --set compressor_type=abstractive
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Setup command
    setup_parser = subparsers.add_parser("setup", help="Setup RECOMP")
    setup_parser.add_argument(
        "--env", action="store_true", help="Update from environment variables"
    )
    setup_parser.add_argument(
        "--env-template", action="store_true", help="Save environment template"
    )
    setup_parser.add_argument(
        "--download-models", action="store_true", help="Download required models"
    )

    # Query command
    query_parser = subparsers.add_parser("query", help="Process a query")
    query_parser.add_argument("query", help="Query to process")
    query_parser.add_argument("--document", help="Path to document file")
    query_parser.add_argument(
        "--sample", action="store_true", help="Use sample documents"
    )
    query_parser.add_argument(
        "--top-k", type=int, default=5, help="Number of documents to retrieve"
    )
    query_parser.add_argument(
        "--no-compress",
        dest="compress",
        action="store_false",
        help="Disable compression",
    )
    query_parser.add_argument(
        "--evaluate", action="store_true", help="Evaluate compression quality"
    )
    query_parser.add_argument(
        "--verbose", action="store_true", help="Show detailed output"
    )
    query_parser.add_argument(
        "--env", action="store_true", help="Update from environment variables"
    )

    # Config command
    config_parser = subparsers.add_parser("config", help="Manage configuration")
    config_parser.add_argument(
        "--show", action="store_true", help="Show current configuration"
    )
    config_parser.add_argument(
        "--set", nargs="+", help="Set configuration values (key=value)"
    )
    config_parser.add_argument("--reset", action="store_true", help="Reset to defaults")
    config_parser.add_argument(
        "--validate", action="store_true", help="Validate configuration"
    )
    config_parser.add_argument(
        "--path", action="store_true", help="Show configuration file path"
    )

    # Server command
    server_parser = subparsers.add_parser(
        "server", help="Start server (not implemented)"
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    try:
        if args.command == "setup":
            cmd_setup(args)
        elif args.command == "query":
            cmd_query(args)
        elif args.command == "config":
            cmd_config(args)
        elif args.command == "server":
            cmd_server(args)
        else:
            parser.print_help()
    except KeyboardInterrupt:
        print("\nOperation cancelled")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
