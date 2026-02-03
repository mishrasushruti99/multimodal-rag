"""
Main Multimodal RAG System
"""
import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from PIL import Image
import numpy as np

import config
from document_processor import DocumentProcessor
from embeddings import MultimodalEmbedder
from vector_db import VectorDatabase


class MultimodalRAG:
    """
    Multimodal Retrieval-Augmented Generation System
    Supports text and image indexing and retrieval
    """
    
    def __init__(self, reset_db: bool = False):
        """
        Initialize the RAG system
        
        Args:
            reset_db: Whether to reset the vector database
        """
        print("Initializing Multimodal RAG System...")
        
        # Initialize components
        self.document_processor = DocumentProcessor()
        self.embedder = MultimodalEmbedder()
        self.vector_db = VectorDatabase()
        
        if reset_db:
            print("Resetting vector database...")
            self.vector_db.reset()
        
        print("RAG System ready!")
    
    def index_document(self, file_path: str) -> Dict[str, Any]:
        """
        Index a document (text or image)
        
        Args:
            file_path: Path to the document
            
        Returns:
            Indexing result with statistics
        """
        print(f"Indexing document: {file_path}")
        
        # Process document into chunks
        chunks = self.document_processor.process_file(file_path)
        
        if not chunks:
            return {
                "success": False,
                "message": "No content extracted from document",
                "chunks_indexed": 0
            }
        
        # Generate embeddings based on content type
        embeddings = []
        for chunk in chunks:
            if chunk["type"] == "text":
                embedding = self.embedder.embed_text(chunk["content"])
                embeddings.append(embedding[0])
            elif chunk["type"] == "image":
                embedding = self.embedder.embed_image(chunk["content"])
                embeddings.append(embedding[0])
        
        embeddings = np.array(embeddings)
        
        # Store in vector database
        self.vector_db.add_documents(chunks, embeddings)
        
        return {
            "success": True,
            "message": f"Successfully indexed {len(chunks)} chunks",
            "chunks_indexed": len(chunks),
            "document_type": chunks[0]["type"] if chunks else "unknown",
            "source": file_path
        }
    
    def index_directory(self, directory_path: str) -> Dict[str, Any]:
        """
        Index all supported files in a directory
        
        Args:
            directory_path: Path to directory
            
        Returns:
            Indexing results
        """
        directory = Path(directory_path)
        if not directory.is_dir():
            return {
                "success": False,
                "message": "Invalid directory path"
            }
        
        results = {
            "success": True,
            "total_files": 0,
            "successful": 0,
            "failed": 0,
            "details": []
        }
        
        # Get all supported files
        all_formats = config.SUPPORTED_TEXT_FORMATS + config.SUPPORTED_IMAGE_FORMATS
        files = [f for f in directory.rglob("*") if f.suffix.lower() in all_formats]
        
        results["total_files"] = len(files)
        
        for file_path in files:
            try:
                result = self.index_document(str(file_path))
                if result["success"]:
                    results["successful"] += 1
                else:
                    results["failed"] += 1
                results["details"].append(result)
            except Exception as e:
                results["failed"] += 1
                results["details"].append({
                    "success": False,
                    "source": str(file_path),
                    "error": str(e)
                })
        
        return results
    
    def search(
        self,
        query: str,
        search_type: str = "text",
        top_k: int = None,
        filter_source: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant documents
        
        Args:
            query: Search query
            search_type: Type of search ("text" or "image" or "multimodal")
            top_k: Number of results to return
            filter_source: Filter by source file
            
        Returns:
            List of relevant documents with similarity scores
        """
        top_k = top_k or config.TOP_K_RESULTS
        
        results = []
        
        if search_type in ["text", "multimodal"]:
            # Text search
            query_embedding = self.embedder.embed_text(query)[0]
            filter_dict = {"source": filter_source} if filter_source else None
            
            text_results = self.vector_db.search(
                query_embedding=query_embedding,
                content_type="text",
                top_k=top_k,
                filter_dict=filter_dict
            )
            results.extend(text_results)
        
        if search_type in ["image", "multimodal"]:
            # Image search using CLIP text encoding
            query_embedding = self.embedder._embed_text_for_image_search(query)
            filter_dict = {"source": filter_source} if filter_source else None
            
            image_results = self.vector_db.search(
                query_embedding=query_embedding,
                content_type="image",
                top_k=top_k,
                filter_dict=filter_dict
            )
            results.extend(image_results)
        
        # Sort by similarity and return top_k
        results.sort(key=lambda x: x["similarity"] if x["similarity"] else 0, reverse=True)
        
        # Filter by threshold
        results = [r for r in results if r["similarity"] and r["similarity"] >= config.SIMILARITY_THRESHOLD]
        
        return results[:top_k]
    
    def get_context(self, query: str, search_type: str = "text", top_k: int = 3) -> str:
        """
        Get context for RAG by searching and formatting results
        
        Args:
            query: Search query
            search_type: Type of search
            top_k: Number of context items
            
        Returns:
            Formatted context string
        """
        results = self.search(query, search_type=search_type, top_k=top_k)
        
        if not results:
            return "No relevant context found."
        
        context_parts = []
        for i, result in enumerate(results, 1):
            source = result["metadata"].get("source", "Unknown")
            content = result["content"]
            similarity = result["similarity"]
            
            context_parts.append(
                f"[Context {i}] (Source: {Path(source).name}, Similarity: {similarity:.3f})\n{content}\n"
            )
        
        return "\n".join(context_parts)
    
    def delete_document(self, source_path: str) -> Dict[str, Any]:
        """
        Delete a document from the index
        
        Args:
            source_path: Path to the source document
            
        Returns:
            Deletion result
        """
        try:
            self.vector_db.delete_by_source(source_path)
            return {
                "success": True,
                "message": f"Deleted document: {source_path}"
            }
        except Exception as e:
            return {
                "success": False,
                "message": f"Error deleting document: {str(e)}"
            }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        db_stats = self.vector_db.get_stats()
        
        return {
            "vector_database": db_stats,
            "models": {
                "text_embedding": config.TEXT_EMBEDDING_MODEL,
                "image_embedding": config.IMAGE_EMBEDDING_MODEL,
                "text_dim": self.embedder.text_dim,
                "image_dim": self.embedder.image_dim
            },
            "config": {
                "chunk_size": config.CHUNK_SIZE,
                "top_k": config.TOP_K_RESULTS,
                "similarity_threshold": config.SIMILARITY_THRESHOLD
            }
        }
    
    def reset(self):
        """Reset the entire system"""
        self.vector_db.reset()
        print("System reset complete")


# Convenience functions for direct usage
def create_rag_system(reset: bool = False) -> MultimodalRAG:
    """Create and return a RAG system instance"""
    return MultimodalRAG(reset_db=reset)
