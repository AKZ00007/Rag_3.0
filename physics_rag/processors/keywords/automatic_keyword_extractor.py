"""
Automatic Keyword Extractor for Physics Chunks
Extracts relevant keywords from each chunk dynamically for better semantic search
"""

import re
import logging
from typing import List, Dict, Any
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.tag import pos_tag

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('averaged_perceptron_tagger')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AutomaticKeywordExtractor:
    """
    Automatically extracts relevant keywords from physics text chunks
    Uses NLP techniques for intelligent keyword extraction
    """
    
    def __init__(self):
        """Initialize the keyword extractor"""
        self.stop_words = set(stopwords.words('english'))
        # Add physics-specific stop words
        self.stop_words.update(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'])
        
        # Physics-specific patterns to look for
        self.physics_patterns = {
            'formulas': r'\b[A-Z][a-z]?\s*=\s*[^=]+\b',  # F = ma, v = u + at
            'units': r'\b(m/s|kg|N|J|W|Hz|m|s|K|°C|V|A|Ω)\b',
            'variables': r'\b([a-z])\b',  # Single letter variables
            'definitions': r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',  # Capitalized terms
        }
        
        logger.info("✅ AutomaticKeywordExtractor initialized")
    
    def extract_keywords_from_chunk(self, text: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Extract keywords from a text chunk using multiple techniques
        
        Args:
            text: The text chunk to analyze
            metadata: Optional metadata about the chunk
            
        Returns:
            Dictionary containing extracted keywords and analysis
        """
        try:
            logger.info(f"🔍 Extracting keywords from chunk: {len(text)} characters")
            
            # Clean and prepare text
            cleaned_text = self._clean_text(text)
            
            # Extract keywords using multiple methods
            keywords = {
                'technical_terms': self._extract_technical_terms(cleaned_text),
                'formulas': self._extract_formulas(cleaned_text),
                'units': self._extract_units(cleaned_text),
                'variables': self._extract_variables(cleaned_text),
                'definitions': self._extract_definitions(cleaned_text),
                'frequent_terms': self._extract_frequent_terms(cleaned_text),
                'context_keywords': self._extract_context_keywords(cleaned_text, metadata),
                'question_keywords': self._extract_question_keywords(cleaned_text)
            }
            
            # Combine all keywords and remove duplicates
            all_keywords = []
            for category, words in keywords.items():
                if isinstance(words, list):
                    all_keywords.extend(words)
                elif isinstance(words, str):
                    all_keywords.append(words)
            
            # Remove duplicates and sort by frequency
            unique_keywords = list(set(all_keywords))
            
            # Calculate keyword importance scores
            keyword_scores = self._calculate_keyword_scores(cleaned_text, unique_keywords)
            
            # Get top keywords by score
            top_keywords = sorted(keyword_scores.items(), key=lambda x: x[1], reverse=True)[:10]
            
            result = {
                'keywords': [kw for kw, score in top_keywords],
                'keyword_scores': dict(top_keywords),
                'keyword_categories': keywords,
                'total_keywords': len(unique_keywords),
                'text_length': len(text),
                'keyword_density': len(unique_keywords) / len(text.split()) if text.split() else 0
            }
            
            logger.info(f"✅ Extracted {len(result['keywords'])} keywords from chunk")
            return result
            
        except Exception as e:
            logger.error(f"❌ Error extracting keywords: {str(e)}")
            return {
                'keywords': [],
                'keyword_scores': {},
                'keyword_categories': {},
                'total_keywords': 0,
                'text_length': len(text),
                'keyword_density': 0
            }
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text for keyword extraction"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        # Remove special characters but keep important ones
        text = re.sub(r'[^\w\s\.\,\;\:\!\?\(\)\[\]\{\}\+\-\=\*\/\^]', '', text)
        return text
    
    def _extract_technical_terms(self, text: str) -> List[str]:
        """Extract technical terms using POS tagging"""
        try:
            # Tokenize and tag parts of speech
            tokens = word_tokenize(text)
            pos_tags = pos_tag(tokens)
            
            technical_terms = []
            for word, tag in pos_tags:
                # Look for nouns, proper nouns, and adjectives
                if tag.startswith(('NN', 'JJ')) and len(word) > 2:
                    if word.lower() not in self.stop_words:
                        technical_terms.append(word.lower())
            
            return list(set(technical_terms))[:15]  # Return top 15 technical terms
            
        except Exception as e:
            logger.error(f"Error extracting technical terms: {str(e)}")
            return []
    
    def _extract_formulas(self, text: str) -> List[str]:
        """Extract mathematical formulas and equations"""
        formulas = []
        
        # Look for common physics formula patterns
        formula_patterns = [
            r'\b[A-Z][a-z]?\s*=\s*[^=]+\b',  # F = ma
            r'\b[A-Z][a-z]?\s*=\s*[A-Z][a-z]?\s*[+\-*/]\s*[A-Z][a-z]?\b',  # v = u + at
            r'\b[A-Z][a-z]?\s*=\s*\d+\.?\d*\b',  # F = 10.5
        ]
        
        for pattern in formula_patterns:
            matches = re.findall(pattern, text)
            formulas.extend(matches)
        
        return list(set(formulas))[:5]  # Return top 5 formulas
    
    def _extract_units(self, text: str) -> List[str]:
        """Extract units of measurement"""
        unit_pattern = r'\b(m/s|kg|N|J|W|Hz|m|s|K|°C|V|A|Ω|Pa|J/kg|m/s²)\b'
        units = re.findall(unit_pattern, text, re.IGNORECASE)
        return list(set(units))
    
    def _extract_variables(self, text: str) -> List[str]:
        """Extract single letter variables"""
        # Look for single letters that are likely variables
        variable_pattern = r'\b([a-z])\b'
        variables = re.findall(variable_pattern, text)
        
        # Filter out common single-letter words
        common_words = {'a', 'i', 'o', 'u', 'x', 'y', 'z'}
        variables = [v for v in variables if v not in common_words]
        
        return list(set(variables))[:10]
    
    def _extract_definitions(self, text: str) -> List[str]:
        """Extract capitalized terms that might be definitions"""
        # Look for capitalized terms (potential definitions)
        definition_pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b'
        definitions = re.findall(definition_pattern, text)
        
        # Filter out common capitalized words
        common_caps = {'The', 'This', 'That', 'These', 'Those', 'When', 'Where', 'What', 'How', 'Why'}
        definitions = [d for d in definitions if d not in common_caps]
        
        return list(set(definitions))[:10]
    
    def _extract_frequent_terms(self, text: str) -> List[str]:
        """Extract frequently occurring terms"""
        # Tokenize and count word frequencies
        words = word_tokenize(text.lower())
        
        # Remove stop words and short words
        words = [word for word in words if word not in self.stop_words and len(word) > 2]
        
        # Count frequencies
        word_freq = Counter(words)
        
        # Get most common words
        frequent_terms = [word for word, count in word_freq.most_common(10)]
        
        return frequent_terms
    
    def _extract_context_keywords(self, text: str, metadata: Dict[str, Any] = None) -> List[str]:
        """Extract context-specific keywords based on metadata"""
        context_keywords = []
        
        if metadata:
            # Add section title keywords
            if metadata.get('section_title'):
                title_words = word_tokenize(metadata['section_title'].lower())
                context_keywords.extend([w for w in title_words if w not in self.stop_words])
            
            # Add chapter title keywords
            if metadata.get('chapter_title'):
                title_words = word_tokenize(metadata['chapter_title'].lower())
                context_keywords.extend([w for w in title_words if w not in self.stop_words])
        
        return list(set(context_keywords))
    
    def _extract_question_keywords(self, text: str) -> List[str]:
        """Extract keywords that might be used in questions"""
        question_keywords = []
        
        # Look for question indicators
        question_patterns = [
            r'what is (\w+)',
            r'how to (\w+)',
            r'why does (\w+)',
            r'when does (\w+)',
            r'where is (\w+)',
            r'calculate (\w+)',
            r'find (\w+)',
            r'determine (\w+)'
        ]
        
        for pattern in question_patterns:
            matches = re.findall(pattern, text.lower())
            question_keywords.extend(matches)
        
        return list(set(question_keywords))[:5]
    
    def _calculate_keyword_scores(self, text: str, keywords: List[str]) -> Dict[str, float]:
        """Calculate importance scores for keywords"""
        scores = {}
        text_lower = text.lower()
        words = text_lower.split()
        total_words = len(words)
        
        for keyword in keywords:
            score = 0.0
            
            # Frequency score
            keyword_count = text_lower.count(keyword.lower())
            frequency_score = keyword_count / total_words if total_words > 0 else 0
            score += frequency_score * 10
            
            # Position score (keywords near the beginning get higher scores)
            keyword_positions = [i for i, word in enumerate(words) if keyword.lower() in word.lower()]
            if keyword_positions:
                avg_position = sum(keyword_positions) / len(keyword_positions)
                position_score = 1.0 - (avg_position / total_words) if total_words > 0 else 0
                score += position_score * 5
            
            # Length score (longer keywords get higher scores)
            length_score = min(len(keyword) / 10.0, 1.0)
            score += length_score * 2
            
            scores[keyword] = round(score, 3)
        
        return scores
    
    def enhance_search_query(self, query: str, chunk_keywords: List[str]) -> str:
        """
        Enhance a search query using extracted keywords
        
        Args:
            query: Original search query
            chunk_keywords: Keywords extracted from chunks
            
        Returns:
            Enhanced search query
        """
        # Find relevant keywords that match the query
        query_lower = query.lower()
        relevant_keywords = []
        
        for keyword in chunk_keywords:
            if keyword.lower() in query_lower or query_lower in keyword.lower():
                relevant_keywords.append(keyword)
        
        # Add relevant keywords to the query
        if relevant_keywords:
            enhanced_query = f"{query} {' '.join(relevant_keywords[:3])}"
            return enhanced_query
        
        return query

# Example usage
if __name__ == "__main__":
    extractor = AutomaticKeywordExtractor()
    
    # Example physics text
    sample_text = """
    Newton's Second Law states that the acceleration of an object is directly proportional 
    to the net force acting on it and inversely proportional to its mass. The mathematical 
    expression is F = ma, where F is the force in Newtons (N), m is the mass in kilograms (kg), 
    and a is the acceleration in meters per second squared (m/s²).
    """
    
    result = extractor.extract_keywords_from_chunk(sample_text)
    print("Extracted Keywords:", result['keywords'])
    print("Keyword Scores:", result['keyword_scores'])
