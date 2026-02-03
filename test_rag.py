"""
Test suite for Multimodal RAG System
"""
import unittest
from pathlib import Path
import tempfile
import shutil
from PIL import Image
import numpy as np

from rag_system import MultimodalRAG
from document_processor import DocumentProcessor
from embeddings import MultimodalEmbedder
from vector_db import VectorDatabase
import config


class TestDocumentProcessor(unittest.TestCase):
    """Test document processing functionality"""
    
    def setUp(self):
        self.processor = DocumentProcessor()
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
    
    def test_text_chunking(self):
        """Test text chunking"""
        text = " ".join(["word"] * 1000)
        chunks = self.processor._chunk_text(text)
        
        self.assertGreater(len(chunks), 1)
        self.assertLess(len(chunks[0].split()), config.CHUNK_SIZE + 10)
    
    def test_process_text_file(self):
        """Test processing a text file"""
        # Create test file
        test_file = Path(self.temp_dir) / "test.txt"
        test_file.write_text("This is a test document for processing.")
        
        # Process
        chunks = self.processor.process_file(str(test_file))
        
        self.assertGreater(len(chunks), 0)
        self.assertEqual(chunks[0]["type"], "text")
        self.assertIn("test document", chunks[0]["content"])


class TestMultimodalEmbedder(unittest.TestCase):
    """Test embedding generation"""
    
    @classmethod
    def setUpClass(cls):
        cls.embedder = MultimodalEmbedder()
    
    def test_text_embedding(self):
        """Test text embedding generation"""
        text = "This is a test sentence."
        embedding = self.embedder.embed_text(text)
        
        self.assertEqual(embedding.shape[0], 1)
        self.assertEqual(embedding.shape[1], self.embedder.text_dim)
    
    def test_text_embedding_batch(self):
        """Test batch text embedding"""
        texts = ["First sentence.", "Second sentence.", "Third sentence."]
        embeddings = self.embedder.embed_text(texts)
        
        self.assertEqual(embeddings.shape[0], 3)
        self.assertEqual(embeddings.shape[1], self.embedder.text_dim)
    
    def test_image_embedding(self):
        """Test image embedding generation"""
        # Create test image
        img = Image.new('RGB', (224, 224), color='red')
        embedding = self.embedder.embed_image(img)
        
        self.assertEqual(embedding.shape[0], 1)
        self.assertEqual(embedding.shape[1], self.embedder.image_dim)
    
    def test_semantic_similarity(self):
        """Test that similar texts have similar embeddings"""
        text1 = "machine learning and artificial intelligence"
        text2 = "AI and ML technologies"
        text3 = "cooking recipes and food preparation"
        
        emb1 = self.embedder.embed_text(text1)[0]
        emb2 = self.embedder.embed_text(text2)[0]
        emb3 = self.embedder.embed_text(text3)[0]
        
        # Cosine similarity
        sim_12 = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        sim_13 = np.dot(emb1, emb3) / (np.linalg.norm(emb1) * np.linalg.norm(emb3))
        
        # Similar texts should have higher similarity
        self.assertGreater(sim_12, sim_13)


class TestVectorDatabase(unittest.TestCase):
    """Test vector database operations"""
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db = VectorDatabase(persist_directory=self.temp_dir)
    
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
    
    def test_add_and_search_text(self):
        """Test adding and searching text documents"""
        documents = [
            {
                "content": "Machine learning is a subset of AI",
                "type": "text",
                "source": "test.txt",
                "chunk_id": 0,
                "metadata": {}
            }
        ]
        
        embeddings = np.random.rand(1, 384).astype(np.float32)
        
        self.db.add_documents(documents, embeddings)
        
        # Search
        results = self.db.search(
            query_embedding=embeddings[0],
            content_type="text",
            top_k=1
        )
        
        self.assertEqual(len(results), 1)
        self.assertIn("Machine learning", results[0]["content"])
    
    def test_get_stats(self):
        """Test database statistics"""
        stats = self.db.get_stats()
        
        self.assertIn("text_documents", stats)
        self.assertIn("image_documents", stats)
        self.assertIn("total_documents", stats)


class TestRAGSystem(unittest.TestCase):
    """Test complete RAG system"""
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        config.VECTOR_DB_DIR.mkdir(exist_ok=True)
        self.rag = MultimodalRAG(reset_db=True)
    
    def tearDown(self):
        if Path(self.temp_dir).exists():
            shutil.rmtree(self.temp_dir)
    
    def test_index_and_search_workflow(self):
        """Test complete workflow: index and search"""
        # Create test document
        test_file = Path(self.temp_dir) / "test_doc.txt"
        test_content = """
        Deep learning is a subset of machine learning that uses neural networks
        with multiple layers. It has revolutionized computer vision and natural
        language processing tasks.
        """
        test_file.write_text(test_content)
        
        # Index
        index_result = self.rag.index_document(str(test_file))
        self.assertTrue(index_result["success"])
        self.assertGreater(index_result["chunks_indexed"], 0)
        
        # Search
        search_results = self.rag.search(
            query="neural networks in AI",
            search_type="text",
            top_k=3
        )
        
        self.assertGreater(len(search_results), 0)
        self.assertIn("similarity", search_results[0])
    
    def test_get_context(self):
        """Test context generation"""
        # Create test document
        test_file = Path(self.temp_dir) / "ai_basics.txt"
        test_file.write_text("Artificial intelligence enables machines to learn and make decisions.")
        
        # Index
        self.rag.index_document(str(test_file))
        
        # Get context
        context = self.rag.get_context("what is AI?", top_k=1)
        
        self.assertIsInstance(context, str)
        self.assertGreater(len(context), 0)
    
    def test_stats(self):
        """Test system statistics"""
        stats = self.rag.get_stats()
        
        self.assertIn("vector_database", stats)
        self.assertIn("models", stats)
        self.assertIn("config", stats)


def run_tests():
    """Run all tests"""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestDocumentProcessor))
    suite.addTests(loader.loadTestsFromTestCase(TestMultimodalEmbedder))
    suite.addTests(loader.loadTestsFromTestCase(TestVectorDatabase))
    suite.addTests(loader.loadTestsFromTestCase(TestRAGSystem))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)
