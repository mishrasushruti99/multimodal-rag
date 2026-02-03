"""
Vector database management using ChromaDB
"""
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional
import numpy as np
import json
from pathlib import Path

import config


class VectorDatabase:
    """Manage vector storage and retrieval with ChromaDB"""
    
    def __init__(self, persist_directory: Optional[str] = None):
        """
        Initialize ChromaDB client
        
        Args:
            persist_directory: Directory to persist the database
        """
        self.persist_directory = persist_directory or config.CHROMA_PERSIST_DIRECTORY
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Create or get collections for different modalities
        self.text_collection = self._get_or_create_collection("text_documents")
        self.image_collection = self._get_or_create_collection("image_documents")
        
        print(f"Vector database initialized at: {self.persist_directory}")
    
    def _get_or_create_collection(self, name: str):
        """Get or create a collection"""
        try:
            collection = self.client.get_collection(name=name)
            print(f"Loaded existing collection: {name}")
        except:
            collection = self.client.create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"}
            )
            print(f"Created new collection: {name}")
        
        return collection
    
    def add_documents(self, documents: List[Dict[str, Any]], embeddings: np.ndarray):
        """
        Add documents to the appropriate collection
        
        Args:
            documents: List of document dictionaries
            embeddings: Document embeddings
        """
        if not documents:
            return
        
        # Separate by type
        text_docs = []
        text_embeddings = []
        image_docs = []
        image_embeddings = []
        
        for doc, embedding in zip(documents, embeddings):
            if doc["type"] == "text":
                text_docs.append(doc)
                text_embeddings.append(embedding)
            elif doc["type"] == "image":
                image_docs.append(doc)
                image_embeddings.append(embedding)
        
        # Add text documents
        if text_docs:
            self._add_to_collection(
                self.text_collection,
                text_docs,
                np.array(text_embeddings)
            )
        
        # Add image documents
        if image_docs:
            self._add_to_collection(
                self.image_collection,
                image_docs,
                np.array(image_embeddings)
            )
    
    def _add_to_collection(self, collection, documents: List[Dict], embeddings: np.ndarray):
        """Add documents to a specific collection"""
        ids = [f"{doc['source']}_{doc['chunk_id']}" for doc in documents]
        
        # Prepare metadata (ChromaDB doesn't support nested dicts)
        metadatas = []
        for doc in documents:
            metadata = {
                "source": doc["source"],
                "chunk_id": doc["chunk_id"],
                "type": doc["type"],
            }
            # Flatten nested metadata
            for key, value in doc.get("metadata", {}).items():
                metadata[f"meta_{key}"] = str(value)
            metadatas.append(metadata)
        
        # Prepare documents (text content)
        doc_texts = [
            doc["content"] if doc["type"] == "text" else f"Image: {doc['source']}"
            for doc in documents
        ]
        
        collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=doc_texts,
            metadatas=metadatas
        )
        
        print(f"Added {len(documents)} documents to {collection.name}")
    
    def search(
        self,
        query_embedding: np.ndarray,
        content_type: str = "text",
        top_k: int = 5,
        filter_dict: Optional[Dict] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents
        
        Args:
            query_embedding: Query embedding vector
            content_type: Type of content to search ("text" or "image")
            top_k: Number of results to return
            filter_dict: Metadata filters
            
        Returns:
            List of matching documents with scores
        """
        collection = self.text_collection if content_type == "text" else self.image_collection
        
        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=filter_dict
        )
        
        # Format results
        formatted_results = []
        for i in range(len(results["ids"][0])):
            result = {
                "id": results["ids"][0][i],
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i] if "distances" in results else None,
                "similarity": 1 - results["distances"][0][i] if "distances" in results else None
            }
            formatted_results.append(result)
        
        return formatted_results
    
    def delete_by_source(self, source: str):
        """Delete all documents from a specific source"""
        # Delete from both collections
        for collection in [self.text_collection, self.image_collection]:
            try:
                collection.delete(where={"source": source})
                print(f"Deleted documents from source: {source}")
            except Exception as e:
                print(f"Error deleting from {collection.name}: {str(e)}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics"""
        return {
            "text_documents": self.text_collection.count(),
            "image_documents": self.image_collection.count(),
            "total_documents": self.text_collection.count() + self.image_collection.count()
        }
    
    def reset(self):
        """Reset the database (delete all collections)"""
        self.client.reset()
        self.text_collection = self._get_or_create_collection("text_documents")
        self.image_collection = self._get_or_create_collection("image_documents")
        print("Database reset complete")
