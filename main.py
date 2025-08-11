"""
Main example script for RAG RECOMP.

This script demonstrates how to use the RECOMP pipeline with both
extractive and abstractive compression methods.
"""

from ragrecomp import RECOMP


def main():
    """Main example function."""
    print("RAG RECOMP - Example Usage")
    print("=" * 40)

    # Create sample documents
    documents = [
        {
            "id": "doc1",
            "text": """Der Nobelpreis für Physik ist eine jährliche Auszeichnung der Königlich-Schwedischen Akademie der Wissenschaften für die herausragendsten Beiträge zur Menschheit im Bereich Physik. Er ist einer der fünf Nobelpreise, die durch das Testament von Alfred Nobel im Jahr 1895 ins Leben gerufen und seit 1901 verliehen werden. Der erste Nobelpreis für Physik wurde an Wilhelm Röntgen für seine Entdeckung der Röntgenstrahlen verliehen.""",
        },
        {
            "id": "doc2",
            "text": """Marie Curie war eine polnisch-stämmige, naturalisierte französische Physikerin und Chemikerin, die bahnbrechende Forschung auf dem Gebiet der Radioaktivität betrieb. Sie war die erste Frau, die einen Nobelpreis gewann, die erste Person und einzige Frau, die den Nobelpreis zweimal gewann, und die einzige Person, die den Nobelpreis in zwei wissenschaftlichen Fachgebieten gewann. Sie gewann 1903 den Nobelpreis für Physik und 1911 den Nobelpreis für Chemie.""",
        },
        {
            "id": "doc3",
            "text": """Albert Einstein war ein deutscher geborener theoretischer Physiker, der weithin als einer der größten und einflussreichsten Wissenschaftler aller Zeiten gilt. Am bekanntesten für die Entwicklung der Relativitätstheorie, machte Einstein auch wichtige Beiträge zur Quantenmechanik und war damit eine zentrale Figur in der revolutionären Umgestaltung des wissenschaftlichen Verständnisses der Natur, die die moderne Physik in den ersten Jahrzehnten des 20. Jahrhunderts vollbrachte. Seine Äquivalenzformel E = mc², die aus der Relativitätstheorie hervorgeht, wurde als 'die berühmteste Gleichung der Welt' bezeichnet.""",
        },
    ]

    # Test queries
    queries = [
        "Wer hat den ersten Nobelpreis für Physik bekommen?",
        "Wer war Marie Curie?",
        "Was ist die Relativitätstheorie?",
    ]

    # Test with extractive compression
    print("\n1. Testing with EXTRACTIVE compression:")
    print("-" * 50)

    recomp_extractive = RECOMP(compressor_type="extractive")
    recomp_extractive.add_documents(documents)

    for query in queries:
        print(f"\nQuery: {query}")
        response = recomp_extractive.process(query)
        print(f"Response: {response}")
        print("-" * 30)

    # Test with abstractive compression
    print("\n2. Testing with ABSTRACTIVE compression:")
    print("-" * 50)

    recomp_abstractive = RECOMP(compressor_type="abstractive")
    recomp_abstractive.add_documents(documents)

    for query in queries:
        print(f"\nQuery: {query}")
        response = recomp_abstractive.process(query)
        print(f"Response: {response}")
        print("-" * 30)

    # Test with detailed output
    print("\n3. Testing with detailed output:")
    print("-" * 50)

    result = recomp_extractive.process(
        queries[0], return_pipeline_info=True, evaluate=True
    )

    print(f"Response: {result['response']}")
    print(f"Pipeline Info:")
    print(f"  - Retrieved documents: {result['pipeline_info']['retrieved_documents']}")
    print(f"  - Compression type: {result['pipeline_info']['compressor_type']}")
    print(f"  - Total time: {result['pipeline_info']['total_time']:.2f}s")
    print(f"  - Retrieval time: {result['pipeline_info']['retrieval_time']:.2f}s")
    print(f"  - Compression time: {result['pipeline_info']['compression_time']:.2f}s")
    print(f"  - Generation time: {result['pipeline_info']['generation_time']:.2f}s")

    if "compression_evaluation" in result:
        eval_info = result["compression_evaluation"]
        print(f"Compression Evaluation:")
        print(f"  - Quality score: {eval_info['quality_score']:.2f}")
        print(f"  - Word count: {eval_info['word_count']}")
        if eval_info["issues"]:
            print(f"  - Issues: {', '.join(eval_info['issues'])}")

    print("\n" + "=" * 40)
    print("Example completed successfully!")


if __name__ == "__main__":
    main()
