"""
Basic usage example for Physics RAG Library
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics_rag.core.config import Config
from physics_rag.processors.chunking import CustomTextSplitter
from physics_rag.processors.keywords import AutomaticKeywordExtractor
from physics_rag.vector_store import QdrantPhysicsService
from physics_rag.ai_services import GPTService

def main():
    """Basic usage example"""
    
    # Initialize configuration
    config = Config()
    
    # Initialize services
    chunker = CustomTextSplitter(chunk_size=1000, chunk_overlap=200)
    keyword_extractor = AutomaticKeywordExtractor()
    qdrant_service = QdrantPhysicsService()
    gpt_service = GPTService()
    
    # Sample physics text
    sample_text = """
    Newton's Second Law states that the acceleration of an object is directly proportional 
    to the net force acting on it and inversely proportional to its mass. The mathematical 
    expression is F = ma, where F is the force in Newtons (N), m is the mass in kilograms (kg), 
    and a is the acceleration in meters per second squared (m/s²).
    
    This law is fundamental to understanding motion and is used extensively in physics 
    calculations. It helps us understand how forces affect the motion of objects and 
    is essential for solving problems involving dynamics.
    """
    
    print("🔬 Physics RAG Library - Basic Usage Example")
    print("=" * 50)
    
    # Step 1: Chunk the text
    print("\n1. Chunking text...")
    chunks = chunker.split_text(sample_text)
    print(f"   Created {len(chunks)} chunks")
    
    # Step 2: Extract keywords from first chunk
    print("\n2. Extracting keywords...")
    if chunks:
        keywords_result = keyword_extractor.extract_keywords_from_chunk(chunks[0])
        print(f"   Extracted keywords: {keywords_result['keywords'][:5]}")
    
    # Step 3: Generate AI explanation
    print("\n3. Generating AI explanation...")
    try:
        explanation = gpt_service.generate_teaching_explanation(
            topic_content=chunks[0] if chunks else sample_text,
            topic_title="Newton's Second Law",
            chapter_title="Dynamics"
        )
        print(f"   Generated explanation with {len(explanation.get('key_points', []))} key points")
    except Exception as e:
        print(f"   Error generating explanation: {e}")
    
    print("\n✅ Basic usage example completed!")

if __name__ == "__main__":
    main()
