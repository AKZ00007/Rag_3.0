# Physics RAG Library

A professional, reusable library for building Retrieval-Augmented Generation (RAG) systems, specifically optimized for educational content like physics textbooks.

## 🏗️ Architecture

```
physics_rag/
├── core/                    # Core library components
│   ├── __init__.py
│   ├── config.py           # Configuration management
│   ├── exceptions.py       # Custom exceptions
│   └── utils.py           # Utility functions
├── processors/             # Text processing pipeline
│   ├── __init__.py
│   ├── chunking/          # Text chunking services
│   ├── enrichment/        # Metadata enrichment
│   └── keywords/          # Keyword extraction
├── vector_store/          # Vector database services
│   ├── __init__.py
│   ├── qdrant_service.py
│   ├── embedding_service.py
│   └── search_service.py
├── ai_services/           # AI integration services
│   ├── __init__.py
│   ├── gpt_service.py
│   └── openai_service.py
├── api/                   # FastAPI integration
│   ├── __init__.py
│   ├── routes/
│   └── middleware/
├── examples/              # Usage examples
├── tests/                 # Test suite
├── setup.py              # Package setup
├── requirements.txt      # Dependencies
└── README.md
```

## 🚀 Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Basic Usage

```python
from physics_rag.core.config import Config
from physics_rag.processors.chunking import TextChunker
from physics_rag.vector_store.qdrant_service import QdrantService
from physics_rag.ai_services.gpt_service import GPTService

# Initialize services
config = Config()
chunker = TextChunker(config)
qdrant_service = QdrantService(config)
gpt_service = GPTService(config)

# Process text
chunks = chunker.chunk_text(text_content)

# Store in vector database
qdrant_service.add_chunks(chunks)

# Generate AI explanations
explanation = gpt_service.generate_explanation(chunk_content)
```

## 🔧 Configuration

Create a `.env` file:

```env
OPENAI_API_KEY=your_openai_api_key
QDRANT_HOST=localhost
QDRANT_PORT=6333
LOG_LEVEL=INFO
```

## 📚 Features

- **Smart Text Chunking**: Preserves semantic boundaries
- **Metadata Enrichment**: Automatic content analysis
- **Vector Search**: Fast semantic similarity search
- **AI Integration**: GPT-powered explanations
- **Keyword Extraction**: Automatic keyword identification
- **Modular Design**: Easy to integrate and extend

## 🔌 Integration Examples

### For Educational Platforms

```python
from physics_rag import PhysicsRAG

rag = PhysicsRAG()
rag.load_textbook("physics_textbook.pdf")
rag.create_knowledge_base()

# Get explanations
explanation = rag.explain_concept("Newton's Laws")
```

### For Chatbots

```python
from physics_rag.ai_services import ChatbotService

chatbot = ChatbotService()
response = chatbot.answer_question("What is momentum?")
```

## 🧪 Testing

```bash
pytest tests/
```

## 📄 License

MIT License - see LICENSE file for details.
