"""
Main Chunking Pipeline for Textbook RAG
Orchestrates the entire chunking and metadata enrichment process
"""

import json
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

from .text_chunker import TextChunker
from .metadata_enricher import MetadataEnricher

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ChunkingPipeline:
    """
    Main pipeline for chunking textbook content with rich metadata
    """
    
    def __init__(self):
        """Initialize the chunking pipeline"""
        self.text_chunker = TextChunker()
        self.metadata_enricher = MetadataEnricher()
        logger.info("✅ ChunkingPipeline initialized")
    
    def process_textbook(self, extracted_text: str, chapter_boundaries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Process the entire textbook and create chunks with metadata
        
        Args:
            extracted_text: Full text extracted from PDF
            chapter_boundaries: List of detected chapter boundaries
            
        Returns:
            Dictionary containing all chunks and search index
        """
        try:
            logger.info("🚀 Starting textbook chunking pipeline")
            
            all_chunks = []
            chapter_chunks = {}
            
            # Process each chapter
            for chapter_info in chapter_boundaries:
                chapter_num = chapter_info['chapter_number']
                # FIX: Use 'title' instead of 'chapter_title' to match actual data structure
                chapter_title = chapter_info['title']  # Changed from 'chapter_title'
                start_line = chapter_info['start_line']
                end_line = chapter_info['end_line']
                
                logger.info(f"📖 Processing Chapter {chapter_num}: {chapter_title}")
                
                # Extract chapter text
                lines = extracted_text.split('\n')
                chapter_text = '\n'.join(lines[start_line:end_line])
                
                # Create chunks for this chapter
                chapter_chunk_info = {
                    'chapter_number': chapter_num,
                    'chapter_title': chapter_title,
                    'start_line': start_line,
                    'end_line': end_line
                }
                
                chunks = self.text_chunker.chunk_text_with_structure(chapter_text, chapter_chunk_info)
                
                # Enrich metadata for each chunk
                enriched_chunks = []
                for chunk in chunks:
                    enriched_chunk = self.metadata_enricher.enrich_chunk_metadata(chunk, chapter_chunk_info)
                    enriched_chunks.append(enriched_chunk)
                
                # Store chapter chunks
                chapter_chunks[f"chapter_{chapter_num}"] = {
                    'chapter_info': chapter_chunk_info,
                    'chunks': enriched_chunks,
                    'chunk_count': len(enriched_chunks)
                }
                
                all_chunks.extend(enriched_chunks)
                
                logger.info(f"✅ Chapter {chapter_num}: Created {len(enriched_chunks)} chunks")
            
            # Create search index
            search_index = self.metadata_enricher.create_search_index(all_chunks)
            
            # Create final result
            result = {
                'total_chunks': len(all_chunks),
                'total_chapters': len(chapter_boundaries),
                'chapters': chapter_chunks,
                'search_index': search_index,
                'pipeline_info': {
                    'chunk_size': 1200,          # Updated to 1200 for bigger chunks
                    'chunk_overlap': 200,        # Updated to 200 for better context
                    'metadata_enriched': True,
                    'search_index_created': True,
                    'quality_validation': True,   # New feature
                    'improved_separators': True  # New feature
                }
            }
            
            logger.info(f"🎯 Pipeline completed: {len(all_chunks)} total chunks created")
            return result
            
        except Exception as e:
            logger.error(f"❌ Error in chunking pipeline: {str(e)}")
            raise
    
    def save_chunks_to_files(self, result: Dict[str, Any], output_dir: str = "chunked_content") -> bool:
        """
        Save chunks to organized files for inspection
        """
        try:
            output_path = Path(output_dir)
            output_path.mkdir(exist_ok=True)
            
            # Save overall result
            with open(output_path / "chunking_result.json", 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            
            # Save individual chapter chunks
            for chapter_key, chapter_data in result['chapters'].items():
                chapter_dir = output_path / chapter_key
                chapter_dir.mkdir(exist_ok=True)
                
                # Save chapter summary
                chapter_summary = {
                    'chapter_info': chapter_data['chapter_info'],
                    'chunk_count': chapter_data['chunk_count'],
                    'chunk_ids': [chunk['chunk_id'] for chunk in chapter_data['chunks']]
                }
                
                with open(chapter_dir / "chapter_summary.json", 'w', encoding='utf-8') as f:
                    json.dump(chapter_summary, f, indent=2, ensure_ascii=False)
                
                # Save individual chunks
                for chunk in chapter_data['chunks']:
                    chunk_file = chapter_dir / f"{chunk['chunk_id']}.json"
                    with open(chunk_file, 'w', encoding='utf-8') as f:
                        json.dump(chunk, f, indent=2, ensure_ascii=False)
            
            # Save search index
            with open(output_path / "search_index.json", 'w', encoding='utf-8') as f:
                json.dump(result['search_index'], f, indent=2, ensure_ascii=False)
            
            logger.info(f"✅ Chunks saved to: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error saving chunks: {str(e)}")
            return False
    
    def get_chunks_by_filter(self, result: Dict[str, Any], filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Get chunks based on various filters
        
        Args:
            result: Result from process_textbook
            filters: Dictionary of filters to apply
            
        Returns:
            List of filtered chunks
        """
        try:
            filtered_chunks = []
            
            for chapter_key, chapter_data in result['chapters'].items():
                for chunk in chapter_data['chunks']:
                    metadata = chunk['metadata']
                    
                    # Apply filters
                    if self._chunk_matches_filters(metadata, filters):
                        filtered_chunks.append(chunk)
            
            logger.info(f"🔍 Filter applied: Found {len(filtered_chunks)} matching chunks")
            return filtered_chunks
            
        except Exception as e:
            logger.error(f"❌ Error applying filters: {str(e)}")
            return []
    
    def _chunk_matches_filters(self, metadata: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        """Check if a chunk matches the given filters"""
        
        for filter_key, filter_value in filters.items():
            if filter_key == 'chapter_number':
                if str(metadata.get('chapter_number', '')) != str(filter_value):
                    return False
            elif filter_key == 'section_number':
                if metadata.get('section_number', '') != filter_value:
                    return False
            elif filter_key == 'content_type':
                if metadata.get('content_type', '') != filter_value:
                    return False
            elif filter_key == 'difficulty_level':
                if metadata.get('difficulty_level', '') != filter_value:
                    return False
            elif filter_key == 'keywords':
                # Check if any of the required keywords are present
                chunk_keywords = set(metadata.get('keywords', []))
                required_keywords = set(filter_value)
                if not required_keywords.intersection(chunk_keywords):
                    return False
            elif filter_key == 'concept_category':
                if metadata.get('concept_category', '') != filter_value:
                    return False
        
        return True
    
    def get_chapter_overview(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get an overview of all chapters and their structure
        """
        overview = {}
        
        for chapter_key, chapter_data in result['chapters'].items():
            chapter_info = chapter_data['chapter_info']
            chunks = chapter_data['chunks']
            
            # Analyze sections in this chapter
            sections = {}
            for chunk in chunks:
                metadata = chunk['metadata']
                section_key = metadata.get('section_number', 'general')
                
                if section_key not in sections:
                    sections[section_key] = {
                        'section_title': metadata.get('section_title', ''),
                        'chunk_count': 0,
                        'content_types': set(),
                        'difficulty_levels': set(),
                        'keywords': set()
                    }
                
                sections[section_key]['chunk_count'] += 1
                sections[section_key]['content_types'].add(metadata.get('content_type', ''))
                sections[section_key]['difficulty_levels'].add(metadata.get('difficulty_level', ''))
                sections[section_key]['keywords'].update(metadata.get('keywords', []))
            
            # Convert sets to lists for JSON serialization
            for section_data in sections.values():
                section_data['content_types'] = list(section_data['content_types'])
                section_data['difficulty_levels'] = list(section_data['difficulty_levels'])
                section_data['keywords'] = list(section_data['keywords'])
            
            overview[chapter_key] = {
                'chapter_info': chapter_info,
                'total_chunks': len(chunks),
                'sections': sections
            }
        
        return overview
