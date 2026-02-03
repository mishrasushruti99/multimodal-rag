"""
Configuration settings for Multimodal RAG System
"""
import os
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
VECTOR_DB_DIR = DATA_DIR / "vector_db"

# Create directories
DATA_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)
VECTOR_DB_DIR.mkdir(exist_ok=True)

# Model configurations
TEXT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
IMAGE_EMBEDDING_MODEL = "openai/clip-vit-base-patch32"

# ChromaDB settings
CHROMA_COLLECTION_NAME = "multimodal_rag"
CHROMA_PERSIST_DIRECTORY = str(VECTOR_DB_DIR)

# Processing settings
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
IMAGE_SIZE = (224, 224)
MAX_FILE_SIZE_MB = 50

# API settings
API_HOST = "0.0.0.0"
API_PORT = 8000
API_RELOAD = True

# Retrieval settings
TOP_K_RESULTS = 5
SIMILARITY_THRESHOLD = 0.3

# Supported file types
SUPPORTED_TEXT_FORMATS = [".txt", ".pdf", ".docx", ".md"]
SUPPORTED_IMAGE_FORMATS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
