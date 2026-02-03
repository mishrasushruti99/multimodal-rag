# Multimodal RAG System

# how to run 
# Setup
bash setup.sh

# Try examples
python examples.py

# Start API server
python api_server.py

# Use CLI
python cli.py index --file document.pdf
python cli.py search "machine learning"


A production-ready **Retrieval-Augmented Generation (RAG)** system that supports both **text** and **image** documents. Built with Python, this system provides powerful semantic search capabilities across multiple modalities.

## 🌟 Features

- **Multimodal Support**: Index and search both text documents (PDF, DOCX, TXT, MD) and images (JPG, PNG, etc.)
- **Advanced Embeddings**: 
  - Text: Sentence Transformers (all-MiniLM-L6-v2)
  - Images: OpenAI CLIP (Vision Transformer)
- **Vector Database**: ChromaDB for efficient similarity search
- **REST API**: FastAPI-based server with full CRUD operations
- **CLI Tool**: Command-line interface for easy interaction
- **Document Processing**: Automatic chunking, metadata extraction, and preprocessing
- **Cross-Modal Search**: Search images using text queries via CLIP

## 📋 Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     User Interface                          │
│              (CLI / REST API / Python SDK)                  │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────┼─────────────────────────────┐
│                             ▼                               │
│                    RAG System Core                          │
│  ┌──────────────────────────────────────────────────────┐  │
│  │         Document Processor                           │  │
│  │  • Text extraction (PDF, DOCX, TXT, MD)             │  │
│  │  • Image loading and preprocessing                   │  │
│  │  • Chunking with overlap                            │  │
│  └──────────────────────────────────────────────────────┘  │
│                             │                               │
│  ┌──────────────────────────┼────────────────────────────┐ │
│  │         Multimodal Embedder                          │ │
│  │  • Text: Sentence Transformers                       │ │
│  │  • Images: CLIP (ViT-B-32)                          │ │
│  │  • Cross-modal encoding                             │ │
│  └──────────────────────────────────────────────────────┘ │
│                             │                               │
│  ┌──────────────────────────▼────────────────────────────┐ │
│  │         Vector Database (ChromaDB)                   │ │
│  │  • Separate collections for text/images              │ │
│  │  • Cosine similarity search                          │ │
│  │  • Metadata filtering                                │ │
│  └──────────────────────────────────────────────────────┘ │
└───────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### Installation

```bash
# Clone or download the project
cd multimodal-rag

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage (Python SDK)

```python
from rag_system import MultimodalRAG

# Initialize the system
rag = MultimodalRAG()

# Index a document
result = rag.index_document("path/to/document.pdf")
print(f"Indexed {result['chunks_indexed']} chunks")

# Search for relevant content
results = rag.search(
    query="machine learning algorithms",
    search_type="text",
    top_k=5
)

for result in results:
    print(f"Similarity: {result['similarity']:.3f}")
    print(f"Content: {result['content'][:200]}...")

# Get formatted context for RAG
context = rag.get_context("What is deep learning?", top_k=3)
print(context)
```

### CLI Usage

```bash
# Index a file
python cli.py index --file path/to/document.pdf

# Index a directory
python cli.py index --directory path/to/documents/

# Search
python cli.py search "machine learning" --type text --top-k 5

# Get RAG context
python cli.py context "What is AI?" --top-k 3 --output context.txt

# View statistics
python cli.py stats

# Delete a document
python cli.py delete path/to/document.pdf

# Reset database
python cli.py reset --confirm
```

### API Server

```bash
# Start the server
python api_server.py

# Server runs at http://localhost:8000
# API documentation at http://localhost:8000/docs
```

#### API Endpoints

- `POST /index` - Index a document
- `POST /search` - Search for documents
- `GET /context` - Get formatted RAG context
- `GET /stats` - Get system statistics
- `DELETE /delete/{source}` - Delete a document
- `POST /reset` - Reset the database

#### Example API Usage

```bash
# Index a document
curl -X POST "http://localhost:8000/index" \
  -F "file=@document.pdf"

# Search
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "machine learning",
    "search_type": "text",
    "top_k": 5
  }'

# Get context
curl "http://localhost:8000/context?query=What%20is%20AI&top_k=3"
```

## 📁 Project Structure

```
multimodal-rag/
├── config.py              # Configuration settings
├── document_processor.py  # Document processing and chunking
├── embeddings.py          # Embedding generation (text + images)
├── vector_db.py          # Vector database management
├── rag_system.py         # Main RAG system orchestrator
├── api_server.py         # FastAPI REST API
├── cli.py                # Command-line interface
├── examples.py           # Usage examples
├── requirements.txt      # Python dependencies
├── README.md            # This file
└── data/                # Data directory (created automatically)
    ├── uploads/         # Uploaded files
    └── vector_db/       # ChromaDB storage
```

## ⚙️ Configuration

Edit `config.py` to customize:

```python
# Model configurations
TEXT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
IMAGE_EMBEDDING_MODEL = "openai/clip-vit-base-patch32"

# Processing settings
CHUNK_SIZE = 512          # Words per chunk
CHUNK_OVERLAP = 50        # Overlap between chunks
IMAGE_SIZE = (224, 224)   # Resize images to this size

# Retrieval settings
TOP_K_RESULTS = 5                # Default number of results
SIMILARITY_THRESHOLD = 0.3       # Minimum similarity score

# API settings
API_HOST = "0.0.0.0"
API_PORT = 8000
```

## 🔧 Advanced Features

### Multimodal Search

Search across both text and images simultaneously:

```python
results = rag.search(
    query="neural networks",
    search_type="multimodal",  # Search both text and images
    top_k=10
)
```

### Cross-Modal Search

Search for images using text descriptions (powered by CLIP):

```python
# Find images matching a text description
results = rag.search(
    query="a cat sitting on a laptop",
    search_type="image",
    top_k=5
)
```

### Source Filtering

Filter results by source document:

```python
results = rag.search(
    query="machine learning",
    filter_source="path/to/specific/document.pdf"
)
```

### Batch Indexing

Index entire directories:

```python
result = rag.index_directory("path/to/documents/")
print(f"Indexed {result['successful']} files")
```

## 📊 Supported File Types

### Text Documents
- `.txt` - Plain text files
- `.pdf` - PDF documents
- `.docx` - Microsoft Word documents
- `.md` - Markdown files

### Images
- `.jpg`, `.jpeg` - JPEG images
- `.png` - PNG images
- `.bmp` - Bitmap images
- `.webp` - WebP images

## 🧪 Examples

Run the examples to see the system in action:

```bash
python examples.py
```

This demonstrates:
1. Basic document indexing and search
2. Multimodal search across multiple documents
3. Advanced features like statistics and context generation

## 🎯 Use Cases

1. **Document Q&A Systems**: Build chatbots that answer questions from your documents
2. **Semantic Search Engines**: Create search systems that understand meaning, not just keywords
3. **Image Search**: Find images using natural language descriptions
4. **Knowledge Base**: Index company documentation, wikis, and resources
5. **Research Assistant**: Search through academic papers and research materials
6. **Content Recommendation**: Find similar documents or images

## 🔒 Performance Considerations

- **Embedding Generation**: First-time model loading takes ~30 seconds
- **Indexing Speed**: ~100-500 documents/minute (depends on size)
- **Search Speed**: <100ms for typical queries
- **Memory Usage**: ~2GB RAM for models + data
- **GPU Support**: Automatic GPU acceleration if CUDA is available

## 🛠️ Troubleshooting

### Models not downloading
```bash
# Manually download models
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```

### ChromaDB errors
```bash
# Reset the database
python cli.py reset --confirm
```

### Memory issues
- Reduce `CHUNK_SIZE` in config.py
- Process fewer documents at once
- Use CPU instead of GPU if GPU memory is limited

## 📚 Dependencies

Core libraries:
- `chromadb` - Vector database
- `sentence-transformers` - Text embeddings
- `open-clip-torch` - Image embeddings (CLIP)
- `transformers` - Model management
- `fastapi` - REST API
- `pypdf2` - PDF processing
- `pillow` - Image processing

## 🤝 Contributing

This is a reference implementation. Feel free to:
- Add support for more file types
- Implement different embedding models
- Add query expansion or reranking
- Improve chunking strategies
- Add authentication to the API

## 📄 License

MIT License - feel free to use this code for your projects.

## 🙏 Acknowledgments

- [Sentence Transformers](https://www.sbert.net/) for text embeddings
- [OpenAI CLIP](https://github.com/openai/CLIP) for multimodal embeddings
- [ChromaDB](https://www.trychroma.com/) for vector storage
- [FastAPI](https://fastapi.tiangolo.com/) for the REST API framework

## 📞 Support

For issues or questions:
1. Check the examples in `examples.py`
2. Review the API documentation at `/docs`
3. Check the configuration in `config.py`

---

**Happy RAG Building! 🚀**
