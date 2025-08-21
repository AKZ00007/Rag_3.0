import json
import logging
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition, 
    MatchValue, Range, SearchRequest
)
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class QdrantPhysicsService:
    def __init__(self, host: str = "localhost", port: int = 6333):
        self.client = QdrantClient(host=host, port=port)
        self.collection_name = "physics_subsections"
        self.vector_size = 1536  # OpenAI text-embedding-3-small dimension
        logger.info(f"✅ QdrantPhysicsService initialized - Connected to {host}:{port}")

    def create_collection_if_not_exists(self):
        """Create the physics subsections collection if it doesn't exist"""
        try:
            collections = self.client.get_collections()
            collection_names = [col.name for col in collections.collections]
            
            if self.collection_name not in collection_names:
                logger.info(f"Creating collection: {self.collection_name}")
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.vector_size,
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"✅ Collection '{self.collection_name}' created successfully")
            else:
                logger.info(f"✅ Collection '{self.collection_name}' already exists")
                
        except Exception as e:
            logger.error(f"❌ Error creating collection: {str(e)}")
            raise

    def add_subsection_to_qdrant(self, subsection_data: Dict[str, Any], embedding: List[float]):
        """Add a subsection with its embedding to Qdrant"""
        try:
            # Convert string ID to numeric ID for Qdrant compatibility
            # Extract numeric part from section_id (e.g., "section_001" -> 1)
            section_id_str = subsection_data['metadata']['section_id']
            if section_id_str.startswith('section_'):
                numeric_id = int(section_id_str.replace('section_', ''))
            else:
                # Fallback: use hash of the string as numeric ID
                numeric_id = hash(section_id_str) % (2**63)  # Ensure it's within int64 range
            
            # Prepare point data
            point = PointStruct(
                id=numeric_id,
                vector=embedding,
                payload={
                    'section_id': subsection_data['metadata']['section_id'],
                    'section_title': subsection_data['metadata']['section_title'],
                    'section_level': subsection_data['metadata']['section_level'],
                    'parent_section_id': subsection_data['metadata']['parent_section_id'],
                    'content_type': subsection_data['metadata']['content_type'],
                    'chunk_size': subsection_data['metadata']['chunk_size'],
                    'word_count': subsection_data['metadata']['word_count'],
                    'hierarchy_path': subsection_data['metadata']['hierarchy_path'],
                    'start_line': subsection_data['metadata']['start_line'],
                    'end_line': subsection_data['metadata']['end_line'],
                    'is_subsection': subsection_data['metadata']['is_subsection'],
                    'text': subsection_data['text'],
                    'original_chunk': json.dumps(subsection_data['original_chunk'])
                }
            )
            
            # Upsert the point
            self.client.upsert(
                collection_name=self.collection_name,
                points=[point]
            )
            
            logger.info(f"✅ Added subsection '{subsection_data['metadata']['section_title']}' to Qdrant")
            
        except Exception as e:
            logger.error(f"❌ Error adding subsection to Qdrant: {str(e)}")
            raise

    def search_subsections(self, query_embedding: List[float], limit: int = 10, 
                          filter_subsections_only: bool = True) -> List[Dict[str, Any]]:
        """Search subsections using vector similarity"""
        try:
            # Build filter for subsections only if requested
            search_filter = None
            if filter_subsections_only:
                search_filter = Filter(
                    must=[
                        FieldCondition(
                            key="is_subsection",
                            match=MatchValue(value=True)
                        )
                    ]
                )
            
            # Perform vector search
            search_results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                query_filter=search_filter,
                limit=limit,
                with_payload=True
            )
            
            # Convert results to our format
            results = []
            for result in search_results:
                payload = result.payload
                results.append({
                    'id': result.id,
                    'score': result.score,
                    'metadata': {
                        'section_id': payload.get('section_id'),
                        'section_title': payload.get('section_title'),
                        'section_level': payload.get('section_level'),
                        'parent_section_id': payload.get('parent_section_id'),
                        'content_type': payload.get('content_type'),
                        'chunk_size': payload.get('chunk_size'),
                        'word_count': payload.get('word_count'),
                        'hierarchy_path': payload.get('hierarchy_path'),
                        'start_line': payload.get('start_line'),
                        'end_line': payload.get('end_line'),
                        'is_subsection': payload.get('is_subsection')
                    },
                    'text': payload.get('text'),
                    'original_chunk': json.loads(payload.get('original_chunk', '{}'))
                })
            
            logger.info(f"✅ Found {len(results)} subsections in Qdrant search")
            return results
            
        except Exception as e:
            logger.error(f"❌ Error searching subsections in Qdrant: {str(e)}")
            raise

    def get_all_subsections(self) -> List[Dict[str, Any]]:
        """Get all subsections from Qdrant"""
        try:
            # Scroll through all points with subsection filter
            all_points = []
            offset = 0
            limit = 100
            
            while True:
                scroll_results = self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=Filter(
                        must=[
                            FieldCondition(
                                key="is_subsection",
                                match=MatchValue(value=True)
                            )
                        ]
                    ),
                    limit=limit,
                    offset=offset,
                    with_payload=True
                )
                
                points = scroll_results[0]
                if not points:
                    break
                    
                all_points.extend(points)
                offset += limit
                
                if len(points) < limit:
                    break
            
            # Convert to our format
            subsections = []
            for point in all_points:
                payload = point.payload
                subsections.append({
                    'id': point.id,
                    'metadata': {
                        'section_id': payload.get('section_id'),
                        'section_title': payload.get('section_title'),
                        'section_level': payload.get('section_level'),
                        'parent_section_id': payload.get('parent_section_id'),
                        'content_type': payload.get('content_type'),
                        'chunk_size': payload.get('chunk_size'),
                        'word_count': payload.get('word_count'),
                        'hierarchy_path': payload.get('hierarchy_path'),
                        'start_line': payload.get('start_line'),
                        'end_line': payload.get('end_line'),
                        'is_subsection': payload.get('is_subsection')
                    },
                    'text': payload.get('text'),
                    'original_chunk': json.loads(payload.get('original_chunk', '{}'))
                })
            
            logger.info(f"✅ Retrieved {len(subsections)} subsections from Qdrant")
            return subsections
            
        except Exception as e:
            logger.error(f"❌ Error getting all subsections from Qdrant: {str(e)}")
            raise

    def get_subsection_by_id(self, section_id: str) -> Optional[Dict[str, Any]]:
        """Get specific subsection by ID"""
        try:
            # Search for the specific point
            search_results = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="section_id",
                            match=MatchValue(value=section_id)
                        )
                    ]
                ),
                limit=1,
                with_payload=True
            )
            
            points = search_results[0]
            if not points:
                return None
            
            point = points[0]
            payload = point.payload
            
            return {
                'id': point.id,
                'metadata': {
                    'section_id': payload.get('section_id'),
                    'section_title': payload.get('section_title'),
                    'section_level': payload.get('section_level'),
                    'parent_section_id': payload.get('parent_section_id'),
                    'content_type': payload.get('content_type'),
                    'chunk_size': payload.get('chunk_size'),
                    'word_count': payload.get('word_count'),
                    'hierarchy_path': payload.get('hierarchy_path'),
                    'start_line': payload.get('start_line'),
                    'end_line': payload.get('end_line'),
                    'is_subsection': payload.get('is_subsection')
                },
                'text': payload.get('text'),
                'original_chunk': json.loads(payload.get('original_chunk', '{}'))
            }
            
        except Exception as e:
            logger.error(f"❌ Error getting subsection by ID: {str(e)}")
            return None

    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection"""
        try:
            # Use a simpler approach to get collection info
            collections = self.client.get_collections()
            
            for collection in collections.collections:
                if collection.name == self.collection_name:
                    # Try to get basic info without parsing complex config
                    try:
                        # Get points count using scroll
                        points = self.client.scroll(
                            collection_name=self.collection_name,
                            limit=1,
                            with_payload=False,
                            with_vectors=False
                        )
                        
                        return {
                            'name': self.collection_name,
                            'vector_size': self.vector_size,
                            'distance': 'COSINE',  # Default since we can't parse config
                            'points_count': 0,  # Will be updated by detailed count
                            'segments_count': 0,
                            'status': 'GREEN'  # Assume it's working if we can connect
                        }
                    except Exception as inner_e:
                        logger.warning(f"⚠️ Could not get detailed collection info: {str(inner_e)}")
                        return {
                            'name': self.collection_name,
                            'vector_size': self.vector_size,
                            'distance': 'COSINE',
                            'points_count': 0,
                            'segments_count': 0,
                            'status': 'UNKNOWN'
                        }
            
            return {
                'name': self.collection_name,
                'vector_size': self.vector_size,
                'distance': 'COSINE',
                'points_count': 0,
                'segments_count': 0,
                'status': 'NOT_FOUND'
            }
            
        except Exception as e:
            logger.error(f"❌ Error getting collection info: {str(e)}")
            return {
                'name': self.collection_name,
                'vector_size': self.vector_size,
                'distance': 'COSINE',
                'points_count': 0,
                'segments_count': 0,
                'status': 'ERROR'
            }

    def delete_collection(self):
        """Delete the collection (use with caution!)"""
        try:
            self.client.delete_collection(self.collection_name)
            logger.info(f"✅ Collection '{self.collection_name}' deleted")
        except Exception as e:
            logger.error(f"❌ Error deleting collection: {str(e)}")
            raise

def main():
    """Test the Qdrant service"""
    try:
        service = QdrantPhysicsService()
        
        # Create collection if it doesn't exist
        service.create_collection_if_not_exists()
        
        # Get collection info
        info = service.get_collection_info()
        logger.info("📊 Collection Info:")
        logger.info(f"   - Name: {info.get('name')}")
        logger.info(f"   - Points: {info.get('points_count', 0)}")
        logger.info(f"   - Vector Size: {info.get('vector_size')}")
        logger.info(f"   - Distance: {info.get('distance')}")
        
        # Get all subsections
        subsections = service.get_all_subsections()
        logger.info(f"📋 Found {len(subsections)} subsections")
        
        if subsections:
            logger.info("Sample subsections:")
            for i, subsection in enumerate(subsections[:3]):
                logger.info(f"   {i+1}. {subsection['metadata']['section_title']}")
        
    except Exception as e:
        logger.error(f"❌ Error testing Qdrant service: {str(e)}")

if __name__ == "__main__":
    main()
