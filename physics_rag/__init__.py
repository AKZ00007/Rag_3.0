"""
Physics RAG Library

A professional, reusable library for building Retrieval-Augmented Generation (RAG) systems,
specifically optimized for educational content like physics textbooks.
"""

__version__ = "1.0.0"
__author__ = "Physics RAG Team"

from .core.config import Config
from .core.physics_rag import PhysicsRAG
from .ai_services.gpt_service import GPTService
from .vector_store.qdrant_service import QdrantPhysicsService
from .processors.chunking.text_chunker import CustomTextSplitter

__all__ = [
    "Config",
    "PhysicsRAG",
    "GPTService", 
    "QdrantPhysicsService",
    "CustomTextSplitter",
]
