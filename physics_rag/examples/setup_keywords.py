"""
Setup script for Automatic Keyword Extraction System
Installs required NLTK data and tests the keyword extraction
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import nltk
import logging
from physics_rag.processors.keywords import AutomaticKeywordExtractor

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def setup_nltk_data():
    """Download required NLTK data for keyword extraction"""
    try:
        logger.info("📥 Setting up NLTK data for automatic keyword extraction...")
        
        # Download required NLTK data
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('averaged_perceptron_tagger', quiet=True)
        
        logger.info("✅ NLTK data setup completed successfully")
        return True
        
    except Exception as e:
        logger.error(f"❌ Error setting up NLTK data: {str(e)}")
        return False

def test_keyword_extraction():
    """Test the automatic keyword extraction system"""
    try:
        logger.info("🧪 Testing automatic keyword extraction...")
        
        # Initialize the keyword extractor
        extractor = AutomaticKeywordExtractor()
        
        # Test with sample physics text
        sample_texts = [
            """
            Newton's Second Law states that the acceleration of an object is directly proportional 
            to the net force acting on it and inversely proportional to its mass. The mathematical 
            expression is F = ma, where F is the force in Newtons (N), m is the mass in kilograms (kg), 
            and a is the acceleration in meters per second squared (m/s²).
            """,
            
            """
            The principle of conservation of energy states that energy cannot be created or destroyed, 
            only transformed from one form to another. In a closed system, the total energy remains 
            constant. This principle is fundamental to understanding various physical phenomena including 
            mechanical energy, thermal energy, and electromagnetic energy.
            """,
            
            """
            Ohm's Law describes the relationship between voltage (V), current (I), and resistance (R) 
            in an electrical circuit. The mathematical relationship is V = IR, where voltage is 
            measured in volts (V), current in amperes (A), and resistance in ohms (Ω).
            """
        ]
        
        for i, text in enumerate(sample_texts, 1):
            logger.info(f"\n📝 Testing Sample {i}:")
            logger.info(f"Text: {text.strip()[:100]}...")
            
            # Extract keywords
            result = extractor.extract_keywords_from_chunk(text)
            
            logger.info(f"✅ Extracted {len(result['keywords'])} keywords:")
            for keyword, score in result['keyword_scores'].items():
                logger.info(f"   - {keyword}: {score}")
            
            logger.info(f"📊 Categories: {list(result['keyword_categories'].keys())}")
        
        logger.info("\n🎉 All keyword extraction tests completed successfully!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Error testing keyword extraction: {str(e)}")
        return False

def main():
    """Main setup function"""
    logger.info("🚀 Setting up Automatic Keyword Extraction System")
    
    # Step 1: Setup NLTK data
    if not setup_nltk_data():
        logger.error("❌ Failed to setup NLTK data")
        return False
    
    # Step 2: Test keyword extraction
    if not test_keyword_extraction():
        logger.error("❌ Failed to test keyword extraction")
        return False
    
    logger.info("✅ Automatic Keyword Extraction System setup completed successfully!")
    logger.info("🎯 You can now use automatic keyword extraction in your chunking pipeline")
    
    return True

if __name__ == "__main__":
    main()
