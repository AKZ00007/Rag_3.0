"""
Utility functions for Physics RAG Library
"""

import logging
import os
from typing import Dict, Any, List, Optional
from pathlib import Path

def setup_logging(level: str = "INFO", format_string: Optional[str] = None) -> logging.Logger:
    """
    Setup logging configuration
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        format_string: Custom format string for logs
        
    Returns:
        Configured logger
    """
    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=format_string
    )
    
    return logging.getLogger(__name__)

def validate_file_path(file_path: str) -> bool:
    """
    Validate if a file exists
    
    Args:
        file_path: Path to the file
        
    Returns:
        True if file exists, False otherwise
    """
    return Path(file_path).exists()

def create_directory_if_not_exists(directory_path: str) -> None:
    """
    Create directory if it doesn't exist
    
    Args:
        directory_path: Path to the directory
    """
    Path(directory_path).mkdir(parents=True, exist_ok=True)

def get_file_extension(file_path: str) -> str:
    """
    Get file extension from file path
    
    Args:
        file_path: Path to the file
        
    Returns:
        File extension (e.g., '.pdf', '.txt')
    """
    return Path(file_path).suffix.lower()

def is_supported_file_type(file_path: str, supported_extensions: List[str] = None) -> bool:
    """
    Check if file type is supported
    
    Args:
        file_path: Path to the file
        supported_extensions: List of supported file extensions
        
    Returns:
        True if file type is supported, False otherwise
    """
    if supported_extensions is None:
        supported_extensions = ['.pdf', '.txt', '.docx', '.md']
    
    file_extension = get_file_extension(file_path)
    return file_extension in supported_extensions

def clean_text(text: str) -> str:
    """
    Clean and normalize text
    
    Args:
        text: Raw text to clean
        
    Returns:
        Cleaned text
    """
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove special characters but keep important ones
    import re
    text = re.sub(r'[^\w\s\.\,\;\:\!\?\(\)\[\]\{\}\+\-\=\*\/\^]', '', text)
    
    return text.strip()

def chunk_text_by_sentences(text: str, max_chunk_size: int = 1000) -> List[str]:
    """
    Split text into chunks by sentences
    
    Args:
        text: Text to chunk
        max_chunk_size: Maximum size of each chunk
        
    Returns:
        List of text chunks
    """
    import re
    
    # Split by sentences
    sentences = re.split(r'[.!?]+', text)
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
            
        # If adding this sentence would exceed max size, start new chunk
        if len(current_chunk) + len(sentence) > max_chunk_size and current_chunk:
            chunks.append(current_chunk.strip())
            current_chunk = sentence
        else:
            current_chunk += " " + sentence if current_chunk else sentence
    
    # Add the last chunk
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks

def safe_get(dictionary: Dict[str, Any], key: str, default: Any = None) -> Any:
    """
    Safely get value from dictionary
    
    Args:
        dictionary: Dictionary to search
        key: Key to look for
        default: Default value if key not found
        
    Returns:
        Value from dictionary or default
    """
    return dictionary.get(key, default)

def merge_metadata(metadata1: Dict[str, Any], metadata2: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge two metadata dictionaries
    
    Args:
        metadata1: First metadata dictionary
        metadata2: Second metadata dictionary
        
    Returns:
        Merged metadata dictionary
    """
    merged = metadata1.copy()
    merged.update(metadata2)
    return merged
