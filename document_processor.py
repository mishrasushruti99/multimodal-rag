"""
Document processing module for text, images, and PDFs
"""
import io
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from PIL import Image
import PyPDF2
from docx import Document

import config


class DocumentProcessor:
    """Process different document types into chunks for embedding"""
    
    def __init__(self):
        self.chunk_size = config.CHUNK_SIZE
        self.chunk_overlap = config.CHUNK_OVERLAP
    
    def process_file(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Process a file and return chunks with metadata
        
        Args:
            file_path: Path to the file to process
            
        Returns:
            List of dictionaries containing chunks and metadata
        """
        file_path = Path(file_path)
        file_extension = file_path.suffix.lower()
        
        if file_extension in config.SUPPORTED_TEXT_FORMATS:
            return self._process_text_document(file_path)
        elif file_extension in config.SUPPORTED_IMAGE_FORMATS:
            return self._process_image(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")
    
    def _process_text_document(self, file_path: Path) -> List[Dict[str, Any]]:
        """Process text-based documents"""
        text = self._extract_text(file_path)
        chunks = self._chunk_text(text)
        
        return [
            {
                "content": chunk,
                "type": "text",
                "source": str(file_path),
                "chunk_id": i,
                "metadata": {
                    "file_name": file_path.name,
                    "file_type": file_path.suffix
                }
            }
            for i, chunk in enumerate(chunks)
        ]
    
    def _process_image(self, file_path: Path) -> List[Dict[str, Any]]:
        """Process image files"""
        try:
            image = Image.open(file_path)
            # Resize if needed
            if image.size != config.IMAGE_SIZE:
                image = image.resize(config.IMAGE_SIZE)
            
            return [
                {
                    "content": image,
                    "type": "image",
                    "source": str(file_path),
                    "chunk_id": 0,
                    "metadata": {
                        "file_name": file_path.name,
                        "file_type": file_path.suffix,
                        "dimensions": image.size
                    }
                }
            ]
        except Exception as e:
            raise ValueError(f"Error processing image {file_path}: {str(e)}")
    
    def _extract_text(self, file_path: Path) -> str:
        """Extract text from various file formats"""
        extension = file_path.suffix.lower()
        
        if extension == ".txt" or extension == ".md":
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        
        elif extension == ".pdf":
            return self._extract_pdf_text(file_path)
        
        elif extension == ".docx":
            return self._extract_docx_text(file_path)
        
        else:
            raise ValueError(f"Unsupported text format: {extension}")
    
    def _extract_pdf_text(self, file_path: Path) -> str:
        """Extract text from PDF files"""
        text = ""
        try:
            with open(file_path, "rb") as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            raise ValueError(f"Error extracting PDF text: {str(e)}")
        return text
    
    def _extract_docx_text(self, file_path: Path) -> str:
        """Extract text from DOCX files"""
        try:
            doc = Document(file_path)
            return "\n".join([paragraph.text for paragraph in doc.paragraphs])
        except Exception as e:
            raise ValueError(f"Error extracting DOCX text: {str(e)}")
    
    def _chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks"""
        if not text.strip():
            return []
        
        # Simple word-based chunking
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
            chunk_words = words[i:i + self.chunk_size]
            chunk = " ".join(chunk_words)
            if chunk.strip():
                chunks.append(chunk)
        
        return chunks if chunks else [text]


class MultimodalChunk:
    """Represents a chunk of multimodal content"""
    
    def __init__(self, content: Any, chunk_type: str, source: str, 
                 chunk_id: int, metadata: Optional[Dict] = None):
        self.content = content
        self.type = chunk_type
        self.source = source
        self.chunk_id = chunk_id
        self.metadata = metadata or {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation"""
        return {
            "content": self.content if self.type == "text" else str(self.content),
            "type": self.type,
            "source": self.source,
            "chunk_id": self.chunk_id,
            "metadata": self.metadata
        }
