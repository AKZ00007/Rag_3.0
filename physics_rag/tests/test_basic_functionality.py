"""
Basic functionality tests for Physics RAG Library
"""

import sys
import os
import unittest
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics_rag.core.config import Config
from physics_rag.core.utils import clean_text, chunk_text_by_sentences
from physics_rag.processors.chunking import CustomTextSplitter
from physics_rag.processors.keywords import AutomaticKeywordExtractor

class TestBasicFunctionality(unittest.TestCase):
    """Test basic functionality of the library"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.config = Config()
        self.sample_text = """
        Newton's Second Law states that the acceleration of an object is directly proportional 
        to the net force acting on it and inversely proportional to its mass. The mathematical 
        expression is F = ma, where F is the force in Newtons (N), m is the mass in kilograms (kg), 
        and a is the acceleration in meters per second squared (m/s²).
        """
    
    def test_config_initialization(self):
        """Test that configuration initializes correctly"""
        self.assertIsNotNone(self.config)
        self.assertIsNotNone(self.config.OPENAI_API_KEY)
    
    def test_clean_text(self):
        """Test text cleaning functionality"""
        dirty_text = "  This   is   a   test   text   with   extra   spaces.  "
        cleaned = clean_text(dirty_text)
        self.assertEqual(cleaned, "This is a test text with extra spaces.")
    
    def test_chunk_text_by_sentences(self):
        """Test sentence-based text chunking"""
        text = "This is sentence one. This is sentence two. This is sentence three."
        chunks = chunk_text_by_sentences(text, max_chunk_size=50)
        self.assertIsInstance(chunks, list)
        self.assertGreater(len(chunks), 0)
    
    def test_text_chunker(self):
        """Test the CustomTextSplitter"""
        chunker = CustomTextSplitter(chunk_size=100, chunk_overlap=20)
        chunks = chunker.split_text(self.sample_text)
        self.assertIsInstance(chunks, list)
        self.assertGreater(len(chunks), 0)
    
    def test_keyword_extractor(self):
        """Test the AutomaticKeywordExtractor"""
        extractor = AutomaticKeywordExtractor()
        result = extractor.extract_keywords_from_chunk(self.sample_text)
        
        self.assertIsInstance(result, dict)
        self.assertIn('keywords', result)
        self.assertIn('keyword_scores', result)
        self.assertIsInstance(result['keywords'], list)
    
    def test_keyword_extractor_with_metadata(self):
        """Test keyword extraction with metadata"""
        extractor = AutomaticKeywordExtractor()
        metadata = {
            'section_title': 'Newton\'s Laws',
            'chapter_title': 'Dynamics'
        }
        result = extractor.extract_keywords_from_chunk(self.sample_text, metadata)
        
        self.assertIsInstance(result, dict)
        self.assertIn('keywords', result)
        self.assertGreater(len(result['keywords']), 0)

if __name__ == '__main__':
    unittest.main()
