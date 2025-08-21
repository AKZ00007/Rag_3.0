"""
Search Service for RAG System
Provides high-level search functionality combining embeddings and vector search
"""

import logging
from typing import List, Dict, Any, Optional
from .embedding_service import EmbeddingService
from .vector_store import VectorStore

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SearchService:
    """
    High-level search service that combines embedding generation and vector search
    Provides semantic search capabilities for the RAG system
    """
    
    def __init__(self, collection_name: str = "physics_chunks"):
        """
        Initialize the search service
        
        Args:
            collection_name: Name of the Qdrant collection to search
        """
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore(collection_name=collection_name)
        
        logger.info(f"✅ SearchService initialized with collection: {collection_name}")
    
    def semantic_search(
        self, 
        query: str, 
        limit: int = 5,
        score_threshold: float = 0.7,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Perform semantic search using embeddings and enhanced metadata
        
        Args:
            query: Search query
            limit: Maximum number of results
            score_threshold: Minimum similarity score
            filters: Optional filters for metadata
            
        Returns:
            List of search results with metadata
        """
        try:
            logger.info(f"🔍 Performing semantic search for: {query}")
            
            # Generate embedding for the query
            query_embedding = self.embedding_service.generate_single_embedding(query)
            
            # Enhance query with relevant keywords if available
            enhanced_query = self._enhance_query_with_keywords(query)
            
            # Perform vector search
            search_results = self.vector_store.search_similar(
                query_embedding=query_embedding,
                limit=limit * 2,  # Get more results for filtering
                score_threshold=score_threshold
            )
            
            # Apply metadata filters if provided
            if filters:
                search_results = self._apply_metadata_filters(search_results, filters)
            
            # Enhance results with keyword relevance
            enhanced_results = self._enhance_results_with_keywords(search_results, query)
            
            # Sort by enhanced relevance score
            enhanced_results.sort(key=lambda x: x.get('enhanced_score', 0), reverse=True)
            
            # Return top results
            final_results = enhanced_results[:limit]
            
            logger.info(f"✅ Found {len(final_results)} relevant results")
            return final_results
            
        except Exception as e:
            logger.error(f"❌ Error in semantic search: {str(e)}")
            return []
    
    def _enhance_query_with_keywords(self, query: str) -> str:
        """Enhance search query with relevant keywords from the database"""
        try:
            # Get some sample chunks to extract common keywords
            sample_chunks = self.vector_store.get_sample_chunks(limit=10)
            
            all_keywords = []
            for chunk in sample_chunks:
                if 'metadata' in chunk and 'keywords' in chunk['metadata']:
                    all_keywords.extend(chunk['metadata']['keywords'])
            
            # Find keywords that match the query
            query_lower = query.lower()
            relevant_keywords = [
                kw for kw in all_keywords 
                if kw.lower() in query_lower or query_lower in kw.lower()
            ]
            
            # Add relevant keywords to the query
            if relevant_keywords:
                enhanced_query = f"{query} {' '.join(relevant_keywords[:3])}"
                logger.info(f"Enhanced query: {enhanced_query}")
                return enhanced_query
            
            return query
            
        except Exception as e:
            logger.error(f"Error enhancing query: {str(e)}")
            return query
    
    def _enhance_results_with_keywords(self, results: List[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
        """Enhance search results with keyword relevance scoring"""
        enhanced_results = []
        query_lower = query.lower()
        
        for result in results:
            enhanced_result = result.copy()
            
            # Base score from vector similarity
            base_score = result.get('similarity_score', 0)
            
            # Keyword relevance bonus
            keyword_bonus = 0.0
            if 'metadata' in result and 'keywords' in result['metadata']:
                chunk_keywords = result['metadata']['keywords']
                
                # Check for exact keyword matches
                for keyword in chunk_keywords:
                    if keyword.lower() in query_lower or query_lower in keyword.lower():
                        keyword_bonus += 0.2  # Boost for keyword matches
                
                # Check for search boost terms
                if 'search_boost_terms' in result['metadata']:
                    boost_terms = result['metadata']['search_boost_terms']
                    for term in boost_terms:
                        if term.lower() in query_lower:
                            keyword_bonus += 0.3  # Higher boost for search boost terms
            
            # Calculate enhanced score
            enhanced_score = min(1.0, base_score + keyword_bonus)
            enhanced_result['enhanced_score'] = enhanced_score
            enhanced_result['keyword_bonus'] = keyword_bonus
            
            enhanced_results.append(enhanced_result)
        
        return enhanced_results
    
    def _apply_metadata_filters(self, results: List[Dict[str, Any]], filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Apply metadata filters to search results"""
        filtered_results = []
        
        for result in results:
            if 'metadata' not in result:
                continue
                
            metadata = result['metadata']
            matches_filters = True
            
            for filter_key, filter_value in filters.items():
                if filter_key == 'keywords':
                    # Check if any required keywords are present
                    chunk_keywords = metadata.get('keywords', [])
                    if not any(kw.lower() in [ck.lower() for ck in chunk_keywords] for kw in filter_value):
                        matches_filters = False
                        break
                
                elif filter_key == 'semantic_tags':
                    # Check semantic tags
                    chunk_tags = metadata.get('semantic_tags', [])
                    if not any(tag in chunk_tags for tag in filter_value):
                        matches_filters = False
                        break
                
                elif filter_key == 'concept_complexity':
                    # Check complexity level
                    if metadata.get('concept_complexity') != filter_value:
                        matches_filters = False
                        break
                
                elif filter_key in metadata:
                    # Direct metadata field comparison
                    if metadata[filter_key] != filter_value:
                        matches_filters = False
                        break
            
            if matches_filters:
                filtered_results.append(result)
        
        return filtered_results
    
    def search_by_chapter(
        self, 
        query: str, 
        chapter_number: str,
        limit: int = 5,
        score_threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """
        Search for content within a specific chapter
        
        Args:
            query: Search query
            chapter_number: Chapter number to search within
            limit: Maximum number of results
            score_threshold: Minimum similarity score
            
        Returns:
            List of search results from the specified chapter
        """
        filters = {'chapter_number': chapter_number}
        return self.semantic_search(query, limit, score_threshold, filters)
    
    def search_by_difficulty(
        self, 
        query: str, 
        difficulty_level: str,
        limit: int = 5,
        score_threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """
        Search for content at a specific difficulty level
        
        Args:
            query: Search query
            difficulty_level: Difficulty level (beginner, intermediate, advanced)
            limit: Maximum number of results
            score_threshold: Minimum similarity score
            
        Returns:
            List of search results at the specified difficulty level
        """
        filters = {'difficulty_level': difficulty_level}
        return self.semantic_search(query, limit, score_threshold, filters)
    
    def search_by_content_type(
        self, 
        query: str, 
        content_type: str,
        limit: int = 5,
        score_threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """
        Search for specific types of content (definitions, examples, formulas)
        
        Args:
            query: Search query
            content_type: Type of content to search for
            limit: Maximum number of results
            score_threshold: Minimum similarity score
            
        Returns:
            List of search results of the specified content type
        """
        filters = {'content_type': content_type}
        return self.semantic_search(query, limit, score_threshold, filters)
    
    def hybrid_search(
        self, 
        query: str, 
        keyword_filters: Optional[Dict[str, Any]] = None,
        semantic_filters: Optional[Dict[str, Any]] = None,
        limit: int = 5,
        score_threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """
        Perform hybrid search combining semantic similarity and metadata filtering
        
        Args:
            query: Search query
            keyword_filters: Metadata-based filters
            semantic_filters: Additional semantic filters
            limit: Maximum number of results
            score_threshold: Minimum similarity score
            
        Returns:
            List of search results
        """
        try:
            logger.info(f"🔍 Performing hybrid search for: '{query}'")
            
            # Combine filters
            all_filters = {}
            if keyword_filters:
                all_filters.update(keyword_filters)
            if semantic_filters:
                all_filters.update(semantic_filters)
            
            # Perform semantic search with combined filters
            results = self.semantic_search(
                query=query,
                limit=limit,
                score_threshold=score_threshold,
                filters=all_filters if all_filters else None
            )
            
            logger.info(f"✅ Hybrid search completed with {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"❌ Error in hybrid search: {str(e)}")
            return []
    
    def get_search_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the search collection
        
        Returns:
            Dictionary with collection statistics
        """
        try:
            collection_info = self.vector_store.get_collection_info()
            
            stats = {
                'collection_name': collection_info.get('name', 'Unknown'),
                'vector_size': collection_info.get('vector_size', 0),
                'total_chunks': collection_info.get('points_count', 0),
                'embedding_model': self.embedding_service.model_name,
                'embedding_dimension': self.embedding_service.get_embedding_dimension()
            }
            
            logger.info(f"✅ Retrieved search statistics: {stats}")
            return stats
            
        except Exception as e:
            logger.error(f"❌ Error getting search statistics: {str(e)}")
            return {}
