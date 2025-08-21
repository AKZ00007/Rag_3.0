"""
Main PhysicsRAG class - Unified interface for the Physics RAG Library
"""

import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

from .config import Config
from .exceptions import PhysicsRAGError, ConfigurationError, ProcessingError
from .utils import setup_logging, validate_file_path, create_directory_if_not_exists

from ..processors.chunking import CustomTextSplitter, ChunkingPipeline
from ..processors.keywords import AutomaticKeywordExtractor
from ..processors.enrichment import EnhancedMetadataEnricher
from ..vector_store import QdrantPhysicsService, EmbeddingService
from ..ai_services import GPTService

class PhysicsRAG:
    """
    Main class for Physics RAG Library
    
    Provides a unified interface for:
    - Text processing and chunking
    - Keyword extraction
    - Vector database operations
    - AI-powered explanations and Q&A
    """
    
    def __init__(self, config: Optional[Config] = None):
        """
        Initialize PhysicsRAG
        
        Args:
            config: Configuration object (optional)
        """
        # Setup logging
        self.logger = setup_logging()
        
        # Initialize configuration
        self.config = config or Config()
        
        # Initialize services
        self._initialize_services()
        
        self.logger.info("✅ PhysicsRAG initialized successfully")
    
    def _initialize_services(self):
        """Initialize all services"""
        try:
            # Text processing services
            self.chunker = CustomTextSplitter(
                chunk_size=self.config.CHUNK_SIZE,
                chunk_overlap=self.config.CHUNK_OVERLAP
            )
            self.chunking_pipeline = ChunkingPipeline()
            self.keyword_extractor = AutomaticKeywordExtractor()
            self.metadata_enricher = EnhancedMetadataEnricher()
            
            # Vector database services
            self.qdrant_service = QdrantPhysicsService()
            self.embedding_service = EmbeddingService()
            
            # AI services
            self.gpt_service = GPTService()
            
            self.logger.info("✅ All services initialized")
            
        except Exception as e:
            raise ConfigurationError(f"Failed to initialize services: {str(e)}")
    
    def load_textbook(self, file_path: str) -> Dict[str, Any]:
        """
        Load and process a textbook file
        
        Args:
            file_path: Path to the textbook file
            
        Returns:
            Dictionary with processing results
        """
        try:
            if not validate_file_path(file_path):
                raise ProcessingError(f"File not found: {file_path}")
            
            self.logger.info(f"📚 Loading textbook: {file_path}")
            
            # For now, we'll assume it's a text file
            # In a real implementation, you'd handle different file types
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Process the content
            return self.process_content(content, Path(file_path).stem)
            
        except Exception as e:
            raise ProcessingError(f"Failed to load textbook: {str(e)}")
    
    def process_content(self, content: str, title: str = "Physics Content") -> Dict[str, Any]:
        """
        Process text content through the full pipeline
        
        Args:
            content: Text content to process
            title: Title for the content
            
        Returns:
            Dictionary with processing results
        """
        try:
            self.logger.info(f"🔄 Processing content: {title}")
            
            # Step 1: Chunk the content
            chunks = self.chunker.split_text(content)
            self.logger.info(f"   Created {len(chunks)} chunks")
            
            # Step 2: Process each chunk
            processed_chunks = []
            for i, chunk in enumerate(chunks):
                # Extract keywords
                keywords_result = self.keyword_extractor.extract_keywords_from_chunk(chunk)
                
                # Enrich metadata
                metadata = {
                    'chunk_id': f"{title.lower().replace(' ', '_')}_chunk_{i}",
                    'title': title,
                    'chunk_index': i,
                    'keywords': keywords_result['keywords'],
                    'keyword_scores': keywords_result['keyword_scores']
                }
                
                # Enrich with additional metadata
                enriched_metadata = self.metadata_enricher.enrich_metadata(chunk, metadata)
                
                chunk_data = {
                    'text': chunk,
                    'metadata': enriched_metadata
                }
                
                processed_chunks.append(chunk_data)
            
            self.logger.info(f"   Processed {len(processed_chunks)} chunks")
            
            return {
                'title': title,
                'total_chunks': len(processed_chunks),
                'chunks': processed_chunks,
                'processing_info': {
                    'chunk_size': self.config.CHUNK_SIZE,
                    'chunk_overlap': self.config.CHUNK_OVERLAP
                }
            }
            
        except Exception as e:
            raise ProcessingError(f"Failed to process content: {str(e)}")
    
    def create_knowledge_base(self, processed_content: Dict[str, Any]) -> bool:
        """
        Create a knowledge base from processed content
        
        Args:
            processed_content: Output from process_content()
            
        Returns:
            True if successful
        """
        try:
            self.logger.info("🗄️ Creating knowledge base")
            
            # Initialize vector database
            self.qdrant_service.create_collection_if_not_exists()
            
            # Add chunks to vector database
            for chunk in processed_content['chunks']:
                # Create embedding
                embedding = self.embedding_service.create_embedding(chunk['text'])
                
                # Add to Qdrant
                self.qdrant_service.add_subsection_to_qdrant(chunk, embedding)
            
            self.logger.info(f"✅ Knowledge base created with {len(processed_content['chunks'])} chunks")
            return True
            
        except Exception as e:
            raise ProcessingError(f"Failed to create knowledge base: {str(e)}")
    
    def explain_concept(self, concept: str, difficulty_level: str = "intermediate") -> Dict[str, Any]:
        """
        Explain a physics concept
        
        Args:
            concept: Concept to explain
            difficulty_level: Difficulty level (beginner, intermediate, advanced)
            
        Returns:
            Dictionary with explanation
        """
        try:
            self.logger.info(f"📖 Explaining concept: {concept}")
            
            explanation = self.gpt_service.generate_teaching_explanation(
                topic_content=f"Explain {concept} at {difficulty_level} level",
                topic_title=concept,
                chapter_title="Physics Concepts"
            )
            
            return {
                'concept': concept,
                'difficulty_level': difficulty_level,
                'explanation': explanation['explanation'],
                'key_points': explanation['key_points'],
                'examples': explanation['examples'],
                'study_tips': explanation['study_tips']
            }
            
        except Exception as e:
            raise ProcessingError(f"Failed to explain concept: {str(e)}")
    
    def answer_question(self, question: str) -> Dict[str, Any]:
        """
        Answer a physics question using the knowledge base
        
        Args:
            question: Question to answer
            
        Returns:
            Dictionary with answer
        """
        try:
            self.logger.info(f"🎓 Answering question: {question}")
            
            # Search the knowledge base
            # For now, we'll use a simple approach
            # In a real implementation, you'd search the vector database
            
            answer = self.gpt_service.generate_question_answer(
                question=question,
                context_chunks=[{
                    'chapter': 'Physics',
                    'section': 'General Physics',
                    'text': 'Physics is the study of matter, energy, and their interactions.'
                }]
            )
            
            return {
                'question': question,
                'answer': answer['answer'],
                'confidence': answer['confidence'],
                'sources': answer['sources']
            }
            
        except Exception as e:
            raise ProcessingError(f"Failed to answer question: {str(e)}")
    
    def generate_quiz(self, topic: str, num_questions: int = 5) -> Dict[str, Any]:
        """
        Generate a quiz for a topic
        
        Args:
            topic: Topic to generate quiz for
            num_questions: Number of questions to generate
            
        Returns:
            Dictionary with quiz
        """
        try:
            self.logger.info(f"🎯 Generating quiz for: {topic}")
            
            quiz = self.gpt_service.generate_quiz_from_chapter(
                chapter_context=f"Generate questions about {topic}",
                chapter_title=topic,
                num_questions=num_questions
            )
            
            return quiz
            
        except Exception as e:
            raise ProcessingError(f"Failed to generate quiz: {str(e)}")
    
    def search_content(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Search the knowledge base
        
        Args:
            query: Search query
            limit: Maximum number of results
            
        Returns:
            List of search results
        """
        try:
            self.logger.info(f"🔍 Searching for: {query}")
            
            # Create embedding for query
            query_embedding = self.embedding_service.create_embedding(query)
            
            # Search in Qdrant
            results = self.qdrant_service.search_subsections(
                query_embedding=query_embedding,
                limit=limit
            )
            
            return results
            
        except Exception as e:
            raise ProcessingError(f"Failed to search content: {str(e)}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the knowledge base
        
        Returns:
            Dictionary with statistics
        """
        try:
            info = self.qdrant_service.get_collection_info()
            return {
                'total_chunks': info.get('points_count', 0),
                'collection_name': self.qdrant_service.collection_name,
                'vector_size': self.qdrant_service.vector_size
            }
            
        except Exception as e:
            raise ProcessingError(f"Failed to get statistics: {str(e)}")
