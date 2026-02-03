"""
Example usage of the Multimodal RAG System
"""
from rag_system import MultimodalRAG
from pathlib import Path
import config


def example_basic_usage():
    """Basic usage example"""
    print("="*80)
    print("EXAMPLE 1: Basic Usage")
    print("="*80)
    
    # Initialize RAG system
    rag = MultimodalRAG()
    
    # Create sample text file
    sample_text = """
    Artificial Intelligence and Machine Learning
    
    Artificial Intelligence (AI) is revolutionizing how we interact with technology.
    Machine learning, a subset of AI, enables computers to learn from data without
    explicit programming. Deep learning, using neural networks, has achieved
    remarkable results in image recognition, natural language processing, and
    game playing.
    
    Key areas of AI include:
    - Computer Vision: Understanding images and videos
    - Natural Language Processing: Understanding and generating text
    - Robotics: Creating intelligent physical systems
    - Expert Systems: Decision-making in specialized domains
    """
    
    sample_file = config.UPLOAD_DIR / "sample_ai.txt"
    with open(sample_file, "w") as f:
        f.write(sample_text)
    
    # Index the document
    print("\n1. Indexing document...")
    result = rag.index_document(str(sample_file))
    print(f"   Result: {result['message']}")
    
    # Search
    print("\n2. Searching for 'machine learning'...")
    results = rag.search("machine learning", search_type="text", top_k=3)
    
    for i, result in enumerate(results, 1):
        print(f"\n   Result {i}:")
        print(f"   Similarity: {result['similarity']:.4f}")
        print(f"   Content: {result['content'][:100]}...")
    
    # Get context
    print("\n3. Getting context for RAG...")
    context = rag.get_context("What is deep learning?", top_k=2)
    print(f"   Context retrieved ({len(context)} chars)")
    
    print("\n✓ Basic usage example complete!\n")


def example_multimodal_search():
    """Example of multimodal search"""
    print("="*80)
    print("EXAMPLE 2: Multimodal Search")
    print("="*80)
    
    rag = MultimodalRAG()
    
    # Create multiple documents
    docs = {
        "computer_vision.txt": """
        Computer vision is a field of AI that enables computers to interpret
        visual information from the world. Applications include facial recognition,
        object detection, autonomous vehicles, and medical image analysis.
        """,
        
        "nlp.txt": """
        Natural Language Processing (NLP) allows computers to understand and
        generate human language. Modern NLP uses transformer models like BERT
        and GPT for tasks like translation, summarization, and question answering.
        """,
        
        "robotics.txt": """
        Robotics combines AI with mechanical engineering to create intelligent
        machines. Modern robots use sensors, actuators, and AI algorithms to
        perceive and interact with their environment autonomously.
        """
    }
    
    print("\n1. Indexing multiple documents...")
    for filename, content in docs.items():
        file_path = config.UPLOAD_DIR / filename
        with open(file_path, "w") as f:
            f.write(content)
        
        result = rag.index_document(str(file_path))
        print(f"   - {filename}: {result['chunks_indexed']} chunks")
    
    # Perform searches
    queries = [
        "understanding visual data",
        "language models and text generation",
        "autonomous machines"
    ]
    
    print("\n2. Performing searches...")
    for query in queries:
        print(f"\n   Query: '{query}'")
        results = rag.search(query, search_type="text", top_k=2)
        
        if results:
            best = results[0]
            source = Path(best['metadata']['source']).name
            print(f"   Best match: {source} (similarity: {best['similarity']:.4f})")
    
    print("\n✓ Multimodal search example complete!\n")


def example_advanced_features():
    """Example of advanced features"""
    print("="*80)
    print("EXAMPLE 3: Advanced Features")
    print("="*80)
    
    rag = MultimodalRAG()
    
    # Get statistics
    print("\n1. System Statistics:")
    stats = rag.get_stats()
    print(f"   Total documents: {stats['vector_database']['total_documents']}")
    print(f"   Text documents: {stats['vector_database']['text_documents']}")
    print(f"   Image documents: {stats['vector_database']['image_documents']}")
    print(f"   Text embedding dim: {stats['models']['text_dim']}")
    print(f"   Image embedding dim: {stats['models']['image_dim']}")
    
    # Search with filters
    print("\n2. Filtered Search:")
    results = rag.search(
        "artificial intelligence",
        search_type="text",
        top_k=5
    )
    
    print(f"   Found {len(results)} results")
    
    # Get formatted context
    print("\n3. RAG Context Generation:")
    context = rag.get_context("Explain computer vision", top_k=2)
    print(f"   Generated context:\n")
    print("   " + context.replace("\n", "\n   ")[:300] + "...")
    
    print("\n✓ Advanced features example complete!\n")


def main():
    """Run all examples"""
    print("\n" + "="*80)
    print("MULTIMODAL RAG SYSTEM - EXAMPLES")
    print("="*80 + "\n")
    
    try:
        example_basic_usage()
        example_multimodal_search()
        example_advanced_features()
        
        print("="*80)
        print("ALL EXAMPLES COMPLETED SUCCESSFULLY!")
        print("="*80 + "\n")
        
    except Exception as e:
        print(f"\n✗ Error running examples: {str(e)}\n")
        raise


if __name__ == "__main__":
    main()
