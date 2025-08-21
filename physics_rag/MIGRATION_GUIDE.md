# Migration Guide: From Old Structure to New Physics RAG Library

## 🎯 Overview

Your Physics RAG system has been reorganized into a professional, reusable library structure. This guide helps you migrate from the old scattered files to the new organized structure.

## 📁 Old vs New Structure

### Old Structure (Scattered Files)
```
Git/
├── automatic_keyword_extractor.py
├── chunking/
│   ├── chunking_pipeline.py
│   ├── metadata_enricher.py
│   └── text_chunker.py
├── config_cleaned.py
├── create_vector_database.py
├── enhanced_metadata_enricher.py
├── gpt_service.py
├── populate_qdrant.py
├── requirements.txt
├── setup_automatic_keywords.py
└── vector_db/
    ├── embedding_service.py
    ├── qdrant_service.py
    ├── search_service.py
    ├── subsection_search_service.py
    └── vector_store.py
```

### New Structure (Organized Library)
```
physics_rag/
├── core/                           # Core components
│   ├── __init__.py
│   ├── config.py                  # Enhanced config
│   ├── exceptions.py              # Custom exceptions
│   ├── utils.py                   # Utility functions
│   └── physics_rag.py             # Main unified interface
├── processors/                    # Text processing
│   ├── __init__.py
│   ├── chunking/                  # Text chunking services
│   ├── enrichment/                # Metadata enrichment
│   └── keywords/                  # Keyword extraction
├── vector_store/                  # Vector database services
│   ├── __init__.py
│   ├── qdrant_service.py
│   ├── embedding_service.py
│   ├── search_service.py
│   ├── subsection_search_service.py
│   └── vector_store.py
├── ai_services/                   # AI integration
│   ├── __init__.py
│   └── gpt_service.py
├── api/                          # Future API integration
├── examples/                     # Usage examples
├── tests/                        # Test suite
├── cli.py                        # Command-line interface
├── setup.py                      # Package setup
├── requirements.txt              # Dependencies
├── env.example                   # Environment template
└── README.md                     # Documentation
```

## 🔄 Migration Steps

### Step 1: Update Imports

#### Old Import Style:
```python
from automatic_keyword_extractor import AutomaticKeywordExtractor
from chunking.text_chunker import CustomTextSplitter
from vector_db.qdrant_service import QdrantPhysicsService
from gpt_service import GPTService
```

#### New Import Style:
```python
from physics_rag import PhysicsRAG, AutomaticKeywordExtractor, CustomTextSplitter
from physics_rag.vector_store import QdrantPhysicsService
from physics_rag.ai_services import GPTService
```

### Step 2: Update Configuration

#### Old Style:
```python
from config_cleaned import *
```

#### New Style:
```python
from physics_rag.core.config import Config
config = Config()
```

### Step 3: Use the Unified Interface

#### Old Style (Multiple Services):
```python
# Initialize multiple services
chunker = CustomTextSplitter()
keyword_extractor = AutomaticKeywordExtractor()
qdrant_service = QdrantPhysicsService()
gpt_service = GPTService()

# Use them separately
chunks = chunker.split_text(text)
keywords = keyword_extractor.extract_keywords_from_chunk(chunk)
```

#### New Style (Unified Interface):
```python
from physics_rag import PhysicsRAG

# Initialize once
rag = PhysicsRAG()

# Use unified interface
result = rag.process_content(text, "My Physics Content")
explanation = rag.explain_concept("momentum", "beginner")
answer = rag.answer_question("What is force?")
```

## 🚀 New Features

### 1. Unified Interface
```python
from physics_rag import PhysicsRAG

rag = PhysicsRAG()

# Load and process textbook
result = rag.load_textbook("physics_textbook.pdf")

# Create knowledge base
rag.create_knowledge_base(result)

# Get explanations
explanation = rag.explain_concept("Newton's Laws", "intermediate")

# Answer questions
answer = rag.answer_question("What is momentum?")

# Generate quizzes
quiz = rag.generate_quiz("Dynamics", 5)

# Search content
results = rag.search_content("force and motion", 10)
```

### 2. Command-Line Interface
```bash
# Explain concepts
physics-rag explain "momentum" --level beginner

# Generate quizzes
physics-rag quiz "Newton's Laws" --questions 5

# Answer questions
physics-rag answer "What is force?"

# Process files
physics-rag process physics_textbook.txt --create-kb

# Search knowledge base
physics-rag search "energy conservation" --limit 10

# Get statistics
physics-rag stats
```

### 3. Better Error Handling
```python
from physics_rag.core.exceptions import PhysicsRAGError, ProcessingError

try:
    rag = PhysicsRAG()
    result = rag.process_content(text)
except ProcessingError as e:
    print(f"Processing failed: {e}")
except PhysicsRAGError as e:
    print(f"General error: {e}")
```

### 4. Utility Functions
```python
from physics_rag.core.utils import clean_text, chunk_text_by_sentences

# Clean text
cleaned = clean_text(dirty_text)

# Chunk by sentences
chunks = chunk_text_by_sentences(text, max_chunk_size=1000)
```

## 📚 Examples

### Educational Platform Integration
```python
from physics_rag import PhysicsRAG

class EducationalPlatform:
    def __init__(self):
        self.rag = PhysicsRAG()
    
    def load_course(self, content, title):
        return self.rag.process_content(content, title)
    
    def answer_student_question(self, question):
        return self.rag.answer_question(question)
    
    def generate_quiz(self, topic, num_questions=5):
        return self.rag.generate_quiz(topic, num_questions)
```

### Chatbot Integration
```python
from physics_rag import PhysicsRAG

class PhysicsChatbot:
    def __init__(self):
        self.rag = PhysicsRAG()
    
    def respond(self, user_message):
        if "explain" in user_message.lower():
            concept = extract_concept(user_message)
            return self.rag.explain_concept(concept)
        elif "?" in user_message:
            return self.rag.answer_question(user_message)
        else:
            return "I can explain physics concepts or answer questions. Try asking me something!"
```

## 🔧 Configuration

### Environment Variables
Create a `.env` file based on `env.example`:
```env
OPENAI_API_KEY=your_openai_api_key_here
QDRANT_HOST=localhost
QDRANT_PORT=6333
LOG_LEVEL=INFO
```

### Custom Configuration
```python
from physics_rag.core.config import Config

config = Config()
config.CHUNK_SIZE = 1500  # Custom chunk size
config.CHUNK_OVERLAP = 300  # Custom overlap

rag = PhysicsRAG(config)
```

## 🧪 Testing

Run the test suite:
```bash
cd physics_rag
python -m pytest tests/
```

## 📦 Installation

### Development Installation
```bash
cd physics_rag
pip install -e .
```

### Production Installation
```bash
pip install physics-rag
```

## 🎉 Benefits of New Structure

1. **Modularity**: Each component is self-contained and reusable
2. **Professional Standards**: Proper Python package structure
3. **Easy Integration**: Simple import and unified interface
4. **Better Error Handling**: Custom exceptions and proper error messages
5. **Documentation**: Comprehensive examples and documentation
6. **Testing**: Built-in test suite
7. **CLI Interface**: Command-line tools for quick access
8. **Configuration Management**: Centralized configuration with environment support

## 🆘 Need Help?

- Check the `examples/` directory for usage examples
- Run `python physics_rag/cli.py --help` for CLI help
- Review the test files in `tests/` for implementation details
- Check the README.md for comprehensive documentation
