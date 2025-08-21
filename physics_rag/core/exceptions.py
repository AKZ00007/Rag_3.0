"""
Custom exceptions for Physics RAG Library
"""

class PhysicsRAGError(Exception):
    """Base exception for Physics RAG Library"""
    pass

class ConfigurationError(PhysicsRAGError):
    """Raised when there's a configuration error"""
    pass

class ProcessingError(PhysicsRAGError):
    """Raised when text processing fails"""
    pass

class VectorStoreError(PhysicsRAGError):
    """Raised when vector store operations fail"""
    pass

class AIServiceError(PhysicsRAGError):
    """Raised when AI service operations fail"""
    pass

class ChunkingError(ProcessingError):
    """Raised when text chunking fails"""
    pass

class EmbeddingError(VectorStoreError):
    """Raised when embedding creation fails"""
    pass

class SearchError(VectorStoreError):
    """Raised when search operations fail"""
    pass
