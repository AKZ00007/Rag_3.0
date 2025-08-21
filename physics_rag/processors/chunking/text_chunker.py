"""
Advanced Text Chunker for Textbook RAG
Custom implementation without external dependencies
"""

import re
import logging
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class ChunkMetadata:
    """Metadata structure for each chunk"""
    chunk_id: str
    chapter_number: str
    chapter_title: str
    section_number: str = ""
    section_title: str = ""
    subsection_number: str = ""
    subsection_title: str = ""
    content_type: str = "explanatory_text"
    difficulty_level: str = "intermediate"
    keywords: List[str] = None
    context_summary: str = ""
    page_number: int = 0
    start_char_index: int = 0
    end_char_index: int = 0
    chunk_index: int = 0

class CustomTextSplitter:
    """
    Custom text splitter optimized for textbook content
    Ensures semantic integrity without external dependencies
    """
    
    def __init__(self, chunk_size: int = 1200, chunk_overlap: int = 200):
        """
        Initialize the text splitter
        
        Args:
            chunk_size: Target size for each chunk (in characters) - increased to 1200 for bigger chunks
            chunk_overlap: Overlap between chunks (in characters) - increased to 200 for better context
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Improved separator priority - prioritize sentence completion
        self.separators = [
            "\n\n\n",             # Chapter/major section breaks (highest priority)
            "\n\n",               # Paragraph breaks  
            ". ",                 # Sentence endings (very high priority)
            "? ",                 # Question endings
            "! ",                 # Exclamation endings
            "; ",                 # Semicolon breaks
            "\n",                 # Line breaks (lower priority)
            ", ",                 # Comma breaks (lower priority)
            " ",                  # Word breaks (last resort)
        ]
        
        logger.info(f"✅ CustomTextSplitter initialized: chunk_size={chunk_size}, overlap={chunk_overlap}")
    
    def split_text(self, text: str) -> List[str]:
        """
        Split text into chunks while preserving semantic boundaries
        """
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            # Calculate end position for this chunk
            end = start + self.chunk_size
            
            if end >= len(text):
                # Last chunk
                chunks.append(text[start:])
                break
            
            # Find the best break point near the end
            best_break = self._find_best_break(text, start, end)
            
            # Extract the chunk
            chunk = text[start:best_break].strip()
            if chunk:  # Only add non-empty chunks
                chunks.append(chunk)
            
            # Move start position for next chunk (with overlap)
            start = max(best_break - self.chunk_overlap, start + 1)
            
            # Safety check to prevent infinite loops
            if start >= len(text):
                break
        
        logger.info(f"✅ Split text into {len(chunks)} chunks")
        return chunks
    
    def _find_best_break(self, text: str, start: int, target_end: int) -> int:
        """
        Find the best break point near the target end position
        Prioritizes sentence completion over exact character count
        """
        # First priority: Look for sentence endings (highest priority)
        sentence_endings = ['. ', '? ', '! ']
        for ending in sentence_endings:
            # Search backwards from target_end to find the last complete sentence
            search_start = max(start, target_end - 100)  # Search within 100 chars of target
            search_end = min(len(text), target_end + 100)  # Allow more flexibility
            
            last_sentence = text.rfind(ending, search_start, search_end)
            if last_sentence != -1 and last_sentence > start:
                # Found a complete sentence - this is ideal
                logger.debug(f"✅ Found sentence break at position {last_sentence}")
                return last_sentence + len(ending)
        
        # Second priority: Look for paragraph breaks
        paragraph_break = text.rfind('\n\n', start, target_end + 150)
        if paragraph_break != -1 and paragraph_break > start:
            logger.debug(f"✅ Found paragraph break at position {paragraph_break}")
            return paragraph_break + 2
        
        # Third priority: Look for other natural breaks
        for separator in self.separators[3:]:  # Skip sentence endings and paragraph breaks
            # Search backwards from target_end to find the separator
            search_start = max(start, target_end - 100)
            search_end = min(len(text), target_end + 50)
            
            last_pos = text.rfind(separator, search_start, search_end)
            
            if last_pos != -1 and last_pos > start:
                # Found a good break point
                logger.debug(f"✅ Found separator break at position {last_pos}")
                return last_pos + len(separator)
        
        # If no good separator found, break at word boundary
        logger.debug(f"⚠️ No natural break found, using word boundary")
        return self._find_word_boundary(text, target_end)
    
    def _find_word_boundary(self, text: str, position: int) -> int:
        """
        Find the nearest word boundary around the given position
        """
        # Look backwards for a space
        for i in range(position, max(0, position - 100), -1):
            if text[i] == ' ':
                return i + 1
        
        # Look forwards for a space
        for i in range(position, min(len(text), position + 100)):
            if text[i] == ' ':
                return i
        
        # If no space found, just return the position
        return position

class TextChunker:
    """
    Advanced text chunker optimized for textbook content
    Ensures semantic integrity and rich metadata
    """
    
    def __init__(self):
        """Initialize the text chunker with optimal configuration"""
        
        # Use our improved custom text splitter with better parameters
        self.text_splitter = CustomTextSplitter(
            chunk_size=1200,          # Increased to 1200 for bigger, more complete chunks
            chunk_overlap=200         # Increased to 200 for better context preservation
        )
        
        logger.info("✅ TextChunker initialized with improved custom text splitter")
    
    def extract_section_structure(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract section structure from text using regex patterns
        Identifies sections like 2.4 MEASUREMENT OF mass
        """
        sections = []
        
        # Pattern for section headers: 2.4 MEASUREMENT OF mass
        section_pattern = r'^(\d+\.\d+)\s+([A-Z\s]+(?:[A-Z][a-z]+)*)'
        
        lines = text.split('\n')
        for line_num, line in enumerate(lines):
            match = re.match(section_pattern, line.strip())
            if match:
                section_num = match.group(1)
                section_title = match.group(2).strip()
                
                sections.append({
                    'section_number': section_num,
                    'section_title': section_title,
                    'line_number': line_num,
                    'full_text': line.strip()
                })
                
                logger.info(f"📖 Found section: {section_num} - {section_title}")
        
        return sections
    
    def extract_subsection_structure(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract subsection structure from text
        Identifies subsections like 2.4.1, 2.4.2, etc.
        """
        subsections = []
        
        # Pattern for subsection headers: 2.4.1, 2.4.2, etc.
        subsection_pattern = r'^(\d+\.\d+\.\d+)\s+([A-Z\s]+(?:[A-Z][a-z]+)*)'
        
        lines = text.split('\n')
        for line_num, line in enumerate(lines):
            match = re.match(subsection_pattern, line.strip())
            if match:
                subsection_num = match.group(1)
                subsection_title = match.group(2).strip()
                
                subsections.append({
                    'subsection_number': subsection_num,
                    'subsection_title': subsection_title,
                    'line_number': line_num,
                    'full_text': line.strip()
                })
                
                logger.info(f"📚 Found subsection: {subsection_num} - {subsection_title}")
        
        return subsections
    
    def chunk_text_with_structure(self, text: str, chapter_info: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Chunk text while preserving structural information
        """
        try:
            logger.info(f"🔍 Starting chunking for Chapter {chapter_info['chapter_number']}: {chapter_info['chapter_title']}")
            
            # Extract section structure first
            sections = self.extract_section_structure(text)
            subsections = self.extract_subsection_structure(text)
            
            # Create chunks using our custom splitter
            chunks = self.text_splitter.split_text(text)
            
            # Enrich chunks with metadata
            enriched_chunks = []
            
            for chunk_idx, chunk_text in enumerate(chunks):
                # Find which section this chunk belongs to
                section_info = self._find_chunk_section(chunk_text, sections, subsections)
                
                # Create chunk metadata
                chunk_metadata = ChunkMetadata(
                    chunk_id=f"ch{chapter_info['chapter_number']}_chunk_{chunk_idx:03d}",
                    chapter_number=chapter_info['chapter_number'],
                    chapter_title=chapter_info['chapter_title'],
                    section_number=section_info.get('section_number', ''),
                    section_title=section_info.get('section_title', ''),
                    subsection_number=section_info.get('subsection_number', ''),
                    subsection_title=section_info.get('subsection_title', ''),
                    content_type=self._classify_content_type(chunk_text),
                    difficulty_level=self._assess_difficulty(chunk_text),
                    keywords=self._extract_keywords(chunk_text),
                    context_summary=self._generate_context_summary(chunk_text, section_info),
                    chunk_index=chunk_idx,
                    start_char_index=chunk_idx * 1200,  # Updated to match new chunk size
                    end_char_index=(chunk_idx + 1) * 1200
                )
                
                # Validate chunk quality
                quality_validation = self._validate_chunk_quality(chunk_text)
                
                # Create chunk object with quality information
                chunk_obj = {
                    'chunk_id': chunk_metadata.chunk_id,
                    'text': chunk_text,
                    'metadata': chunk_metadata.__dict__,
                    'section_info': section_info,
                    'quality_validation': quality_validation,
                    'chunk_size': len(chunk_text),
                    'word_count': len(chunk_text.split())
                }
                
                enriched_chunks.append(chunk_obj)
                
                # Log chunk quality issues if any
                if quality_validation['issues']:
                    logger.warning(f"⚠️ Chunk {chunk_idx + 1} has quality issues: {quality_validation['issues']}")
                else:
                    logger.info(f"✅ Created high-quality chunk {chunk_idx + 1}/{len(chunks)}: {chunk_metadata.chunk_id}")
            
            logger.info(f"🎯 Successfully created {len(enriched_chunks)} improved chunks for Chapter {chapter_info['chapter_number']}")
            return enriched_chunks
            
        except Exception as e:
            logger.error(f"❌ Error during chunking: {str(e)}")
            raise
    
    def _find_chunk_section(self, chunk_text: str, sections: List[Dict], subsections: List[Dict]) -> Dict[str, Any]:
        """Find which section/subsection a chunk belongs to"""
        
        # Check subsections first (more specific)
        for subsection in subsections:
            if subsection['subsection_title'].lower() in chunk_text.lower():
                return {
                    'section_number': subsection['subsection_number'].rsplit('.', 1)[0],  # Get parent section
                    'section_title': next((s['section_title'] for s in sections if s['section_number'] == subsection['subsection_number'].rsplit('.', 1)[0]), ''),
                    'subsection_number': subsection['subsection_number'],
                    'subsection_title': subsection['subsection_title']
                }
        
        # Check sections
        for section in sections:
            if section['section_title'].lower() in chunk_text.lower():
                return {
                    'section_number': section['section_number'],
                    'section_title': section['section_title'],
                    'subsection_number': '',
                    'subsection_title': ''
                }
        
        # Default return if no section found
        return {
            'section_number': '',
            'section_title': '',
            'subsection_number': '',
            'subsection_title': ''
        }
    
    def _classify_content_type(self, chunk_text: str) -> str:
        """Classify the type of content in the chunk"""
        text_lower = chunk_text.lower()
        
        if any(word in text_lower for word in ['example', 'for example', 'e.g.', 'such as']):
            return 'example'
        elif any(word in text_lower for word in ['definition', 'defined as', 'means', 'refers to']):
            return 'definition'
        elif any(word in text_lower for word in ['formula', 'equation', '=', 'calculate']):
            return 'formula'
        elif any(word in text_lower for word in ['summary', 'conclusion', 'therefore', 'thus']):
            return 'summary'
        else:
            return 'explanatory_text'
    
    def _assess_difficulty(self, chunk_text: str) -> str:
        """Assess the difficulty level of the chunk"""
        text_lower = chunk_text.lower()
        
        # Count technical terms and mathematical expressions
        technical_terms = len(re.findall(r'\b(?:force|energy|velocity|acceleration|momentum|wavelength|frequency|amplitude|resonance|oscillation)\b', text_lower))
        math_expressions = len(re.findall(r'[=+\-*/^√∫∑∏]', chunk_text))
        
        total_complexity = technical_terms + math_expressions
        
        if total_complexity >= 5:
            return 'advanced'
        elif total_complexity >= 2:
            return 'intermediate'
        else:
            return 'beginner'
    
    def _extract_keywords(self, chunk_text: str) -> List[str]:
        """Extract key terms from the chunk using automatic keyword extraction"""
        # Import here to avoid circular imports
        from automatic_keyword_extractor import AutomaticKeywordExtractor
        
        try:
            # Use automatic keyword extraction
            extractor = AutomaticKeywordExtractor()
            keyword_result = extractor.extract_keywords_from_chunk(chunk_text)
            
            # Return top keywords
            return keyword_result.get('keywords', [])[:5]
            
        except Exception as e:
            logger.error(f"Error extracting keywords: {str(e)}")
            # Fallback to simple extraction
            return self._fallback_keyword_extraction(chunk_text)
    
    def _fallback_keyword_extraction(self, chunk_text: str) -> List[str]:
        """Fallback keyword extraction if automatic extraction fails"""
        text_lower = chunk_text.lower()
        
        # Extract capitalized words as potential keywords
        capitalized_words = re.findall(r'\b[A-Z][a-z]+\b', chunk_text)
        
        # Filter out common words
        common_words = {'The', 'This', 'That', 'These', 'Those', 'When', 'Where', 'What', 'How', 'Why'}
        keywords = [word for word in capitalized_words if word not in common_words]
        
        return keywords[:5]  # Return top 5 keywords
    
    def _generate_context_summary(self, chunk_text: str, section_info: Dict) -> str:
        """Generate a brief context summary for the chunk"""
        section_title = section_info.get('section_title', '')
        subsection_title = section_info.get('subsection_title', '')
        
        if subsection_title:
            return f"Content from {section_title} - {subsection_title}"
        elif section_title:
            return f"Content from {section_title}"
        else:
            # Generate from content
            words = chunk_text.split()[:8]
            return f"Explains {' '.join(words)}..."

    def _validate_chunk_quality(self, chunk_text: str) -> Dict[str, Any]:
        """
        Validate the quality of a chunk to ensure it's coherent
        """
        validation = {
            'is_complete_sentence': True,
            'starts_with_capital': True,
            'ends_with_punctuation': True,
            'has_balanced_quotes': True,
            'has_balanced_parentheses': True,
            'issues': []
        }
        
        # Check if chunk starts with a capital letter
        if chunk_text and not chunk_text[0].isupper():
            validation['starts_with_capital'] = False
            validation['issues'].append('Does not start with capital letter')
        
        # Check if chunk ends with proper punctuation
        if chunk_text and not chunk_text.rstrip().endswith(('.', '!', '?', ':', ';')):
            validation['ends_with_punctuation'] = False
            validation['issues'].append('Does not end with proper punctuation')
        
        # Check for balanced quotes
        quote_count = chunk_text.count('"') + chunk_text.count("'")
        if quote_count % 2 != 0:
            validation['has_balanced_quotes'] = False
            validation['issues'].append('Unbalanced quotes')
        
        # Check for balanced parentheses
        open_paren = chunk_text.count('(')
        close_paren = chunk_text.count(')')
        if open_paren != close_paren:
            validation['has_balanced_parentheses'] = False
            validation['issues'].append('Unbalanced parentheses')
        
        # Overall quality score
        validation['quality_score'] = sum([
            validation['starts_with_capital'],
            validation['ends_with_punctuation'],
            validation['has_balanced_quotes'],
            validation['has_balanced_parentheses']
        ]) / 4.0
        
        return validation
