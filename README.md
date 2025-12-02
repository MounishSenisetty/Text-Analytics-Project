# Topic-Aware RAG System with Gemini AI

## Overview
A complete Retrieval-Augmented Generation (RAG) system combining semantic search with Google Gemini AI for accurate, context-aware answers with source citations.

### Key Features
- **Semantic Search** using Google Gemini text-embedding-004 (768-dim vectors) and FAISS vector index
- **Google Gemini Integration** (gemini-2.5-flash) for intelligent answer generation
- **Source Citations** - AI responses include inline citations with document names and chunk IDs
- **Memory Optimized** - Pre-computed embeddings and offline index building for low-resource environments
- **Interactive UI** - Clean Streamlit interface with 5 pre-computed queries
- **Character-based Chunking** - 300-character chunks with 50-char overlap for optimal retrieval

## Project Structure
```
Text Analytics/
├── data/
│   ├── sample_docs/           # Your source documents (PDF/TXT)
│   ├── faiss_index.bin        # Pre-built FAISS vector index
│   ├── docs_metadata.pkl      # Document chunks metadata
│   ├── precomputed_queries.pkl # Pre-embedded queries
│   └── sample_embeddings.pkl  # Embedding cache
├── src/app/
│   ├── config.py              # Configuration & API keys
│   ├── embedder.py            # Sentence-transformer embeddings
│   ├── indexer.py             # FAISS vector store
│   ├── ingest.py              # Document processing
│   ├── retriever.py           # Semantic search
│   ├── generator.py           # Gemini AI integration
│   ├── reranker.py            # Cross-encoder (optional)
│   └── utils.py               # Text processing utilities
├── app_simple.py              # Main Streamlit application
├── build_index_offline.py     # Build index from documents
├── create_demo_index.py       # Create demo with hash embeddings
├── requirements.txt           # Python dependencies
├── run.sh                     # Linux/Mac startup script
├── run.bat                    # Windows startup script
├── .env                       # API keys (create from .env.example)
├── README.md                  # This file
├── QUICKSTART.md              # Quick start guide
└── METHODOLOGY_REPORT.md      # Detailed methodology
```

## Quick Start

### Prerequisites
- Python 3.10+ (tested with Python 3.14)
- Google Gemini API key ([Get one here](https://aistudio.google.com/app/apikey))
- 8GB+ RAM recommended

### Installation

**Windows:**
```powershell
# 1. Clone/download the project
# 2. Create .env file with your API key
echo GEMINI_API_KEY=your_api_key_here > .env

# 3. Run the application
.\run.bat
```

**Linux/Mac:**
```bash
# 1. Clone/download the project
# 2. Create .env file with your API key
echo "GEMINI_API_KEY=your_api_key_here" > .env

# 3. Make script executable and run
chmod +x run.sh
./run.sh
```

The application will automatically:
- Activate the virtual environment (create if needed)
- Check for required data files
- Build the index if missing
- Launch the Streamlit UI at http://localhost:8501

### Manual Setup (Optional)

If you want to set up manually:

```bash
# 1. Create virtual environment
python -m venv .venv

# 2. Activate environment
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Build index from your documents
python build_index_offline.py

# 5. Run the app
streamlit run app_simple.py
```

## How It Works

1. **Document Processing**: PDFs and text files are extracted and split into 300-character chunks
2. **Embedding**: Each chunk is converted to a 768-dimensional vector using Google's text-embedding-004 model
3. **Indexing**: Vectors are stored in a FAISS index for fast similarity search
4. **Query Processing**: User queries are embedded and matched against the index
5. **Retrieval**: Top-K most similar chunks are retrieved based on L2 distance
6. **Generation**: Google Gemini AI generates answers using retrieved passages as context
7. **Citation**: The AI includes source citations in its response

## Usage

### Pre-computed Queries

The UI comes with 5 pre-computed queries:
- "What is machine learning?"
- "Tell me about cloud computing"
- "What are neural networks?"
- "Explain scalability"
- "What are the benefits of cloud services?"

Simply click a button to see results!

### Configuration

Adjust settings in the sidebar:
- **Top-K Results**: Number of passages to retrieve (1-5)
- **Show Scores**: Display L2 distance scores
- **Enable AI Answer**: Toggle Gemini AI generation

### Adding Your Own Documents

1. Place PDF or TXT files in `data/sample_docs/`
2. Delete `data/faiss_index.bin` and `data/docs_metadata.pkl`
3. Run `python build_index_offline.py`
4. Restart the app

## API Key Setup

### Get a Gemini API Key

1. Visit https://aistudio.google.com/app/apikey
2. Sign in with your Google account
3. Click "Create API Key"
4. Copy the key and add to `.env`:

```
GEMINI_API_KEY=AIzaSy...your-key-here
LLM_PROVIDER=gemini
```

## Troubleshooting

### Memory Errors

If you encounter "paging file too small" errors:
- The demo uses pre-computed embeddings to avoid loading ML models
- Run `create_demo_index.py` to create a lightweight hash-based index
- This works with minimal memory but reduces accuracy

### API Key Errors

```
google.api_core.exceptions.PermissionDenied: 403 API key leaked
```
- Your API key was detected in public code
- Generate a new key from Google AI Studio
- Never commit `.env` to version control

### Import Errors

```
ModuleNotFoundError: No module named 'sentence_transformers'
```
- Ensure virtual environment is activated
- Run `pip install -r requirements.txt`

## Files Explained

- **app_simple.py**: Main Streamlit application (simplified, working version)
- **build_index_offline.py**: Build FAISS index from documents with real embeddings  
- **create_demo_index.py**: Create demo index with hash-based embeddings (low memory)
- **run.sh / run.bat**: Startup scripts for Linux/Mac and Windows
- **.env**: API keys and configuration (create this file)
- **data/**: Contains documents, index, and metadata
- **src/app/**: Core modules for RAG pipeline

## Documentation

- **README.md** (this file): Project overview and quick start
- **QUICKSTART.md**: Step-by-step setup guide
- **METHODOLOGY_REPORT.md**: Complete technical methodology and design decisions

## Technologies Used

- **Python 3.14**: Programming language
- **Google Gemini Embeddings**: Text embeddings (text-embedding-004, 768-dim, FREE)
- **FAISS**: Vector similarity search
- **Google Generative AI**: LLM for answer generation (Gemini 2.5 Flash)
- **Streamlit**: Web UI framework
- **NumPy**: Numerical computing
- **Pickle**: Data serialization


## License

MIT License - Free for academic and commercial use.

## Credits

Built with:
- Google Gemini API (Embeddings + LLM)
- FAISS by Facebook AI Research
- Google Generative AI (Gemini)
- Streamlit

---

**Created for**: Text Analytics Course Project  
**Date**: November 2025  
**Version**: 1.0

# Text-Analytics-Project
