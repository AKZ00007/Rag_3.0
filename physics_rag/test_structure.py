"""
Test script to verify the new Physics RAG Library structure
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test all imports work correctly"""
    print("🔍 Testing imports...")
    
    try:
        # Test core imports
        from physics_rag.core.config import Config
        from physics_rag.core.exceptions import PhysicsRAGError
        from physics_rag.core.utils import clean_text
        print("✅ Core imports successful")
        
        # Test processor imports
        from physics_rag.processors.chunking import CustomTextSplitter, ChunkingPipeline
        from physics_rag.processors.keywords import AutomaticKeywordExtractor
        from physics_rag.processors.enrichment import EnhancedMetadataEnricher, MetadataEnricher
        print("✅ Processor imports successful")
        
        # Test vector store imports
        from physics_rag.vector_store import QdrantPhysicsService, EmbeddingService
        print("✅ Vector store imports successful")
        
        # Test AI services imports
        from physics_rag.ai_services import GPTService
        print("✅ AI services imports successful")
        
        # Test main PhysicsRAG class
        from physics_rag import PhysicsRAG
        print("✅ Main PhysicsRAG import successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Import test failed: {e}")
        return False

def test_configuration():
    """Test configuration works"""
    print("\n🔧 Testing configuration...")
    
    try:
        from physics_rag.core.config import Config
        config = Config()
        
        # Check essential config values
        assert hasattr(config, 'OPENAI_API_KEY'), "Missing OPENAI_API_KEY"
        assert hasattr(config, 'CHUNK_SIZE'), "Missing CHUNK_SIZE"
        assert hasattr(config, 'CHUNK_OVERLAP'), "Missing CHUNK_OVERLAP"
        
        print("✅ Configuration test successful")
        return True
        
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False

def test_utilities():
    """Test utility functions"""
    print("\n🛠️ Testing utilities...")
    
    try:
        from physics_rag.core.utils import clean_text, chunk_text_by_sentences
        
        # Test text cleaning
        dirty_text = "  This   is   a   test   text   with   extra   spaces.  "
        cleaned = clean_text(dirty_text)
        assert cleaned == "This is a test text with extra spaces.", "Text cleaning failed"
        
        # Test chunking
        text = "This is sentence one. This is sentence two. This is sentence three."
        chunks = chunk_text_by_sentences(text, max_chunk_size=50)
        assert len(chunks) > 0, "Chunking failed"
        
        print("✅ Utilities test successful")
        return True
        
    except Exception as e:
        print(f"❌ Utilities test failed: {e}")
        return False

def test_processors():
    """Test processor components"""
    print("\n⚙️ Testing processors...")
    
    try:
        from physics_rag.processors.chunking import CustomTextSplitter
        from physics_rag.processors.keywords import AutomaticKeywordExtractor
        
        # Test text chunker
        chunker = CustomTextSplitter(chunk_size=100, chunk_overlap=20)
        sample_text = "This is a sample text for testing the chunking functionality."
        chunks = chunker.split_text(sample_text)
        assert len(chunks) > 0, "Text chunking failed"
        
        # Test keyword extractor
        extractor = AutomaticKeywordExtractor()
        result = extractor.extract_keywords_from_chunk(sample_text)
        assert 'keywords' in result, "Keyword extraction failed"
        
        print("✅ Processors test successful")
        return True
        
    except Exception as e:
        print(f"❌ Processors test failed: {e}")
        return False

def test_main_class():
    """Test the main PhysicsRAG class"""
    print("\n🎯 Testing main PhysicsRAG class...")
    
    try:
        from physics_rag import PhysicsRAG
        
        # Initialize the main class
        rag = PhysicsRAG()
        
        # Test basic functionality
        sample_text = "Physics is the study of matter and energy."
        result = rag.process_content(sample_text, "Test Content")
        
        assert 'title' in result, "Processing result missing title"
        assert 'total_chunks' in result, "Processing result missing total_chunks"
        assert 'chunks' in result, "Processing result missing chunks"
        
        print("✅ Main class test successful")
        return True
        
    except Exception as e:
        print(f"❌ Main class test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Testing Physics RAG Library Structure")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_configuration,
        test_utilities,
        test_processors,
        test_main_class
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The new structure is working correctly.")
        return True
    else:
        print("❌ Some tests failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
