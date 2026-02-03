"""
Embedding generation module for text and images
"""
import torch
import numpy as np
from typing import List, Union, Any
from sentence_transformers import SentenceTransformer
from PIL import Image
import open_clip

import config


class MultimodalEmbedder:
    """Generate embeddings for text and images"""
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Initialize text embedding model
        print("Loading text embedding model...")
        self.text_model = SentenceTransformer(config.TEXT_EMBEDDING_MODEL)
        self.text_model.to(self.device)
        
        # Initialize image embedding model (CLIP)
        print("Loading image embedding model...")
        self.image_model, _, self.image_preprocess = open_clip.create_model_and_transforms(
            'ViT-B-32',
            pretrained='laion2b_s34b_b79k'
        )
        self.image_model.to(self.device)
        self.image_model.eval()
        
        # Get embedding dimensions
        self.text_dim = self.text_model.get_sentence_embedding_dimension()
        self.image_dim = 512  # CLIP ViT-B-32 embedding dimension
        
        print(f"Text embedding dimension: {self.text_dim}")
        print(f"Image embedding dimension: {self.image_dim}")
    
    def embed_text(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Generate embeddings for text
        
        Args:
            texts: Single text string or list of text strings
            
        Returns:
            Numpy array of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.text_model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False
        )
        
        return embeddings
    
    def embed_image(self, images: Union[Image.Image, List[Image.Image]]) -> np.ndarray:
        """
        Generate embeddings for images using CLIP
        
        Args:
            images: Single PIL Image or list of PIL Images
            
        Returns:
            Numpy array of embeddings
        """
        if isinstance(images, Image.Image):
            images = [images]
        
        # Preprocess images
        image_tensors = torch.stack([
            self.image_preprocess(img) for img in images
        ]).to(self.device)
        
        # Generate embeddings
        with torch.no_grad():
            image_features = self.image_model.encode_image(image_tensors)
            # Normalize embeddings
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        return image_features.cpu().numpy()
    
    def embed_query(self, query: str, query_type: str = "text") -> np.ndarray:
        """
        Generate embedding for a query
        
        Args:
            query: Query text
            query_type: Type of query ("text" or "image")
            
        Returns:
            Query embedding
        """
        if query_type == "text":
            return self.embed_text(query)[0]
        else:
            # For image queries, we can use CLIP's text encoder
            # This allows text-to-image search
            return self._embed_text_for_image_search(query)
    
    def _embed_text_for_image_search(self, text: str) -> np.ndarray:
        """
        Use CLIP's text encoder for text-to-image search
        
        Args:
            text: Text query
            
        Returns:
            Text embedding in image space
        """
        tokenizer = open_clip.get_tokenizer('ViT-B-32')
        text_tokens = tokenizer([text]).to(self.device)
        
        with torch.no_grad():
            text_features = self.image_model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return text_features.cpu().numpy()[0]
    
    def get_embedding_dimension(self, content_type: str) -> int:
        """Get embedding dimension for content type"""
        if content_type == "text":
            return self.text_dim
        elif content_type == "image":
            return self.image_dim
        else:
            raise ValueError(f"Unknown content type: {content_type}")


class EmbeddingCache:
    """Simple cache for embeddings to avoid recomputation"""
    
    def __init__(self, max_size: int = 1000):
        self.cache = {}
        self.max_size = max_size
    
    def get(self, key: str) -> Union[np.ndarray, None]:
        """Get cached embedding"""
        return self.cache.get(key)
    
    def set(self, key: str, embedding: np.ndarray):
        """Cache an embedding"""
        if len(self.cache) >= self.max_size:
            # Simple FIFO eviction
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = embedding
    
    def clear(self):
        """Clear cache"""
        self.cache.clear()
