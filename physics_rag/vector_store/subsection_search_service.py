import json
import logging
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SubsectionSearchService:
    def __init__(self, vector_db_path: str):
        self.vector_db_path = vector_db_path
        self.vector_chunks = []
        self.subsections = []
        self.load_vector_database()
        logger.info("✅ SubsectionSearchService initialized")

    def load_vector_database(self):
        """Load vector database and filter subsections"""
        try:
            with open(self.vector_db_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self.vector_chunks = data.get('chunks', [])
            
            # Filter only subsections (level 3)
            self.subsections = [
                chunk for chunk in self.vector_chunks 
                if chunk.get('metadata', {}).get('section_level') == 3
            ]
            
            logger.info(f"✅ Loaded {len(self.vector_chunks)} total chunks")
            logger.info(f"✅ Found {len(self.subsections)} subsections")
            
        except Exception as e:
            logger.error(f"❌ Error loading vector database: {str(e)}")
            raise

    def get_all_subsections(self) -> List[Dict[str, Any]]:
        """Get all subsections with metadata"""
        return self.subsections

    def get_subsection_by_id(self, section_id: str) -> Optional[Dict[str, Any]]:
        """Get specific subsection by section_id"""
        for subsection in self.subsections:
            if subsection.get('metadata', {}).get('section_id') == section_id:
                return subsection
        return None

    def get_subsection_by_title(self, title: str) -> Optional[Dict[str, Any]]:
        """Get specific subsection by title"""
        for subsection in self.subsections:
            if subsection.get('metadata', {}).get('section_title') == title:
                return subsection
        return None

    def search_subsections(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Search subsections by title or content"""
        query_lower = query.lower()
        results = []
        
        for subsection in self.subsections:
            metadata = subsection.get('metadata', {})
            title = metadata.get('section_title', '').lower()
            content = subsection.get('text', '').lower()
            
            # Check if query matches title or content
            if query_lower in title or query_lower in content:
                results.append(subsection)
                
                if len(results) >= limit:
                    break
        
        return results

    def get_subsection_content(self, section_id: str) -> Optional[str]:
        """Get only the content text of a subsection"""
        subsection = self.get_subsection_by_id(section_id)
        if subsection:
            return subsection.get('text', '')
        return None

    def get_subsection_metadata(self, section_id: str) -> Optional[Dict[str, Any]]:
        """Get metadata of a subsection"""
        subsection = self.get_subsection_by_id(section_id)
        if subsection:
            return subsection.get('metadata', {})
        return None

    def get_subsections_by_parent(self, parent_section_id: str) -> List[Dict[str, Any]]:
        """Get all subsections under a specific parent section"""
        return [
            subsection for subsection in self.subsections
            if subsection.get('metadata', {}).get('parent_section_id') == parent_section_id
        ]

    def get_subsection_statistics(self) -> Dict[str, Any]:
        """Get statistics about subsections"""
        if not self.subsections:
            return {}
        
        content_types = {}
        parent_sections = {}
        
        for subsection in self.subsections:
            metadata = subsection.get('metadata', {})
            
            # Count content types
            content_type = metadata.get('content_type', 'unknown')
            content_types[content_type] = content_types.get(content_type, 0) + 1
            
            # Count parent sections
            parent_id = metadata.get('parent_section_id')
            if parent_id:
                parent_sections[parent_id] = parent_sections.get(parent_id, 0) + 1
        
        return {
            'total_subsections': len(self.subsections),
            'content_types': content_types,
            'parent_sections': parent_sections,
            'avg_chunk_size': np.mean([s.get('metadata', {}).get('chunk_size', 0) for s in self.subsections]),
            'avg_word_count': np.mean([s.get('metadata', {}).get('word_count', 0) for s in self.subsections])
        }

def main():
    """Test the subsection search service"""
    try:
        service = SubsectionSearchService("vector_database/physics_vector_db.json")
        
        # Get statistics
        stats = service.get_subsection_statistics()
        logger.info("📊 Subsection Statistics:")
        logger.info(f"   - Total subsections: {stats.get('total_subsections', 0)}")
        logger.info(f"   - Content types: {stats.get('content_types', {})}")
        logger.info(f"   - Average chunk size: {stats.get('avg_chunk_size', 0):.0f} chars")
        logger.info(f"   - Average word count: {stats.get('avg_word_count', 0):.0f} words")
        
        # Get first few subsections
        subsections = service.get_all_subsections()
        logger.info("📋 Sample Subsections:")
        for i, subsection in enumerate(subsections[:3]):
            metadata = subsection.get('metadata', {})
            logger.info(f"   {i+1}. {metadata.get('section_title', 'Unknown')}")
            logger.info(f"      ID: {metadata.get('section_id', 'Unknown')}")
            logger.info(f"      Content Type: {metadata.get('content_type', 'Unknown')}")
            logger.info(f"      Size: {metadata.get('chunk_size', 0)} chars")
        
    except Exception as e:
        logger.error(f"❌ Error testing subsection search service: {str(e)}")

if __name__ == "__main__":
    main()
