"""
Enhanced Metadata Enricher with Automatic Keyword Extraction
Integrates automatic keyword extraction into the metadata enrichment process
"""

import re
import logging
from typing import List, Dict, Any, Optional
from dataclasses import asdict

# Import our automatic keyword extractor
from automatic_keyword_extractor import AutomaticKeywordExtractor

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EnhancedMetadataEnricher:
    """
    Enhanced metadata enricher that uses automatic keyword extraction
    Provides rich metadata for better search and retrieval capabilities
    """
    
    def __init__(self):
        """Initialize the enhanced metadata enricher"""
        self.keyword_extractor = AutomaticKeywordExtractor()
        logger.info("✅ EnhancedMetadataEnricher initialized with automatic keyword extraction")
    
    def enrich_chunk_metadata(self, chunk: Dict[str, Any], chapter_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Enrich chunk metadata with automatic keyword extraction and additional information
        
        Args:
            chunk: The chunk to enrich
            chapter_info: Information about the chapter
            
        Returns:
            Chunk with enriched metadata
        """
        try:
            metadata = chunk['metadata'].copy()
            text = chunk['text']
            
            # Extract keywords automatically using our keyword extractor
            keyword_result = self.keyword_extractor.extract_keywords_from_chunk(text, metadata)
            
            # Enhanced metadata fields with automatic keywords
            enriched_metadata = {
                **metadata,
                # Automatic keyword extraction results
                'keywords': keyword_result['keywords'],  # Top keywords
                'keyword_scores': keyword_result['keyword_scores'],  # Importance scores
                'keyword_categories': keyword_result['keyword_categories'],  # Categorized keywords
                'total_keywords': keyword_result['total_keywords'],
                'keyword_density': keyword_result['keyword_density'],
                
                # Enhanced searchable text with extracted keywords
                'searchable_text': self._create_enhanced_searchable_text(text, metadata, keyword_result),
                
                # Additional metadata
                'cross_references': self._find_cross_references(text, chapter_info),
                'prerequisites': self._identify_prerequisites(text, metadata),
                'learning_outcomes': self._identify_learning_outcomes(text),
                'estimated_reading_time': self._calculate_reading_time(text),
                'completeness_score': self._assess_completeness(text),
                'coherence_score': self._assess_coherence(text),
                'concept_complexity': self._assess_concept_complexity(text),
                
                # Search enhancement
                'search_boost_terms': self._generate_search_boost_terms(keyword_result),
                'semantic_tags': self._generate_semantic_tags(keyword_result, text)
            }
            
            # Update the chunk with enriched metadata
            chunk['metadata'] = enriched_metadata
            
            logger.info(f"✅ Enhanced metadata for chunk: {metadata.get('chunk_id', 'unknown')} with {len(keyword_result['keywords'])} keywords")
            return chunk
            
        except Exception as e:
            logger.error(f"❌ Error enriching metadata: {str(e)}")
            return chunk
    
    def _create_enhanced_searchable_text(self, text: str, metadata: Dict[str, Any], keyword_result: Dict[str, Any]) -> str:
        """Create enhanced searchable text with extracted keywords"""
        searchable_parts = []
        
        # Add chapter and section info
        if metadata.get('chapter_title'):
            searchable_parts.append(metadata['chapter_title'])
        if metadata.get('section_title'):
            searchable_parts.append(metadata['section_title'])
        if metadata.get('subsection_title'):
            searchable_parts.append(metadata['subsection_title'])
        
        # Add automatically extracted keywords (with higher weight)
        if keyword_result.get('keywords'):
            # Add top keywords multiple times for better search relevance
            top_keywords = keyword_result['keywords'][:5]
            searchable_parts.extend(top_keywords * 2)  # Double weight for top keywords
        
        # Add technical terms
        if keyword_result.get('keyword_categories', {}).get('technical_terms'):
            searchable_parts.extend(keyword_result['keyword_categories']['technical_terms'])
        
        # Add formulas
        if keyword_result.get('keyword_categories', {}).get('formulas'):
            searchable_parts.extend(keyword_result['keyword_categories']['formulas'])
        
        # Add units
        if keyword_result.get('keyword_categories', {}).get('units'):
            searchable_parts.extend(keyword_result['keyword_categories']['units'])
        
        # Add context summary
        if metadata.get('context_summary'):
            searchable_parts.append(metadata['context_summary'])
        
        # Add first few words of content
        words = text.split()[:10]
        searchable_parts.append(' '.join(words))
        
        return ' '.join(searchable_parts)
    
    def _generate_search_boost_terms(self, keyword_result: Dict[str, Any]) -> List[str]:
        """Generate terms that should boost search relevance"""
        boost_terms = []
        
        # Add high-scoring keywords as boost terms
        if keyword_result.get('keyword_scores'):
            high_score_keywords = [
                kw for kw, score in keyword_result['keyword_scores'].items() 
                if score > 5.0  # High importance threshold
            ]
            boost_terms.extend(high_score_keywords)
        
        # Add technical terms
        if keyword_result.get('keyword_categories', {}).get('technical_terms'):
            boost_terms.extend(keyword_result['keyword_categories']['technical_terms'][:3])
        
        # Add formulas
        if keyword_result.get('keyword_categories', {}).get('formulas'):
            boost_terms.extend(keyword_result['keyword_categories']['formulas'])
        
        return list(set(boost_terms))[:10]  # Limit to top 10 boost terms
    
    def _generate_semantic_tags(self, keyword_result: Dict[str, Any], text: str) -> List[str]:
        """Generate semantic tags for the chunk"""
        semantic_tags = []
        
        # Add concept-based tags
        if keyword_result.get('keyword_categories', {}).get('technical_terms'):
            semantic_tags.extend(keyword_result['keyword_categories']['technical_terms'][:5])
        
        # Add formula-based tags
        if keyword_result.get('keyword_categories', {}).get('formulas'):
            semantic_tags.extend([f"formula_{i+1}" for i in range(len(keyword_result['keyword_categories']['formulas']))])
        
        # Add unit-based tags
        if keyword_result.get('keyword_categories', {}).get('units'):
            semantic_tags.extend([f"unit_{unit}" for unit in keyword_result['keyword_categories']['units']])
        
        # Add complexity tag
        if keyword_result.get('keyword_density', 0) > 0.1:
            semantic_tags.append("high_complexity")
        elif keyword_result.get('keyword_density', 0) > 0.05:
            semantic_tags.append("medium_complexity")
        else:
            semantic_tags.append("low_complexity")
        
        return list(set(semantic_tags))
    
    def _find_cross_references(self, text: str, chapter_info: Dict[str, Any]) -> List[Dict[str, str]]:
        """Find potential cross-references to other chapters"""
        cross_refs = []
        text_lower = text.lower()
        
        # Look for references to other chapters
        chapter_refs = re.findall(r'chapter\s+(\d+)', text_lower)
        for ref in chapter_refs:
            if ref != str(chapter_info.get('chapter_number', '')):
                cross_refs.append({
                    'target': f'chapter_{ref}',
                    'type': 'reference',
                    'description': f'References Chapter {ref}'
                })
        
        return cross_refs[:3]  # Limit to top 3 cross-references
    
    def _identify_prerequisites(self, text: str, metadata: Dict[str, Any]) -> List[str]:
        """Identify prerequisite knowledge for this chunk"""
        prerequisites = []
        text_lower = text.lower()
        
        # Check for prerequisite indicators
        if any(word in text_lower for word in ['assume', 'given that', 'we know', 'as we learned']):
            prerequisites.append('basic_physics')
        
        if any(word in text_lower for word in ['mathematics', 'algebra', 'calculus', 'geometry']):
            prerequisites.append('mathematics_algebra')
        
        if any(word in text_lower for word in ['previous chapter', 'earlier', 'before']):
            prerequisites.append('previous_chapters')
        
        return prerequisites
    
    def _identify_learning_outcomes(self, text: str) -> List[str]:
        """Identify what students should learn from this chunk"""
        outcomes = []
        text_lower = text.lower()
        
        # Identify learning outcomes based on content
        if 'definition' in text_lower:
            outcomes.append('define_terms')
        if 'formula' in text_lower or 'equation' in text_lower:
            outcomes.append('apply_formulas')
        if 'example' in text_lower:
            outcomes.append('solve_problems')
        if 'explanation' in text_lower:
            outcomes.append('understand_concepts')
        
        return outcomes
    
    def _calculate_reading_time(self, text: str) -> int:
        """Calculate estimated reading time in minutes"""
        # Average reading speed: 200-250 words per minute for technical content
        word_count = len(text.split())
        reading_time = max(1, word_count // 200)  # Minimum 1 minute
        return reading_time
    
    def _assess_completeness(self, text: str) -> float:
        """Assess how complete the concept coverage is (0-1)"""
        # Simple heuristic based on text length and structure
        sentences = len(re.split(r'[.!?]+', text))
        paragraphs = len(re.split(r'\n\n+', text))
        
        # More sentences and paragraphs suggest more complete coverage
        completeness = min(1.0, (sentences * 0.1 + paragraphs * 0.2))
        return round(completeness, 2)
    
    def _assess_coherence(self, text: str) -> float:
        """Assess how well the chunk flows semantically (0-1)"""
        # Simple heuristic based on transition words and sentence structure
        transition_words = ['therefore', 'thus', 'however', 'moreover', 'furthermore', 'consequently']
        text_lower = text.lower()
        
        transition_count = sum(1 for word in transition_words if word in text_lower)
        sentences = len(re.split(r'[.!?]+', text))
        
        # More transitions relative to sentences suggest better coherence
        coherence = min(1.0, (transition_count * 0.3 + 0.5))  # Base score 0.5
        return round(coherence, 2)
    
    def _assess_concept_complexity(self, text: str) -> str:
        """Assess the complexity level of the concept"""
        # Simple complexity assessment based on text characteristics
        sentences = len(re.split(r'[.!?]+', text))
        words = len(text.split())
        avg_sentence_length = words / sentences if sentences > 0 else 0
        
        # Count technical terms (words with more than 8 characters)
        technical_terms = len([word for word in text.split() if len(word) > 8])
        technical_ratio = technical_terms / words if words > 0 else 0
        
        if avg_sentence_length > 25 or technical_ratio > 0.3:
            return 'advanced'
        elif avg_sentence_length > 15 or technical_ratio > 0.15:
            return 'intermediate'
        else:
            return 'basic'

# Example usage
if __name__ == "__main__":
    enricher = EnhancedMetadataEnricher()
    
    # Example chunk
    sample_chunk = {
        'text': """
        Newton's Second Law states that the acceleration of an object is directly proportional 
        to the net force acting on it and inversely proportional to its mass. The mathematical 
        expression is F = ma, where F is the force in Newtons (N), m is the mass in kilograms (kg), 
        and a is the acceleration in meters per second squared (m/s²).
        """,
        'metadata': {
            'chunk_id': 'chunk_001',
            'chapter_title': 'Laws of Motion',
            'section_title': 'Newton\'s Second Law'
        }
    }
    
    chapter_info = {'chapter_number': '3'}
    
    enriched_chunk = enricher.enrich_chunk_metadata(sample_chunk, chapter_info)
    
    print("Enhanced Metadata:")
    print(f"Keywords: {enriched_chunk['metadata']['keywords']}")
    print(f"Keyword Scores: {enriched_chunk['metadata']['keyword_scores']}")
    print(f"Search Boost Terms: {enriched_chunk['metadata']['search_boost_terms']}")
    print(f"Semantic Tags: {enriched_chunk['metadata']['semantic_tags']}")
