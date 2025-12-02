# Code Files Explanation

## Main Application Files

### 1. `app_simple.py` (Streamlit UI - Main Entry Point)
**Purpose**: Web interface for the RAG system with 3-tab design

**Key Features**:
- **Tab 1 (Type Question)**: Users type custom questions, embedded on-the-fly via Gemini API
- **Tab 2 (Quick Select)**: 5 pre-computed query buttons for instant search (zero-model inference)
- **Tab 3 (Upload Document)**: Upload txt/md files and ask questions about them

**Main Components**:
```python
# Load pre-built index and metadata
@st.cache_resource
def load_data():
    # Loads FAISS index, document metadata, pre-computed queries
    
# Tab 1: Custom query embedding
embedder = Embedder()
qvec = embedder.embed_texts([custom_query])[0]
results = indexer.search(qvec, top_k=3)

# Tab 2: Pre-computed queries (instant)
qvec = precomputed_queries["embeddings"][0]
results = indexer.search(qvec, top_k=3)

# Tab 3: Document upload + temporary index
chunks = chunk_text(file_text, 300, 50)
chunk_embeddings = embedder.embed_texts(chunks)
temp_index = FaissIndexer(768)
temp_index.add(chunk_embeddings)
```

**Sidebar Controls**:
- Top-K slider (1-5 results)
- Show scores toggle
- Use Gemini LLM toggle

---

### 2. `build_index_offline.py` (Index Builder)
**Purpose**: Offline script to build FAISS index from documents

**Workflow**:
1. Read all documents from `data/` directory
2. Chunk documents (300 chars, 50 overlap)
3. Generate embeddings via Gemini API
4. Build FAISS index
5. Save 3 files:
   - `faiss_index.bin` - Vector index
   - `docs_metadata.pkl` - Chunk metadata
   - `sample_embeddings.pkl` - Sample embeddings

**Key Code**:
```python
# Ingest documents
docs = ingest_directory("data/")

# Create embeddings
embedder = Embedder()
texts = [doc['text'] for doc in docs]
embeddings = embedder.embed_texts(texts)

# Build FAISS index
indexer = FaissIndexer(dim=768)
indexer.add(embeddings)
indexer.save("data/faiss_index.bin")
```

**Run**: `python build_index_offline.py` (before starting app)

---

### 3. `precompute_queries.py` (Query Pre-computation)
**Purpose**: Pre-embed 5 common queries to enable zero-model inference

**Queries**:
1. "what is machine learning?"
2. "explain supervised learning"
3. "what is deep learning?"
4. "tell me about neural networks"
5. "what are the types of machine learning?"

**Workflow**:
```python
# Embed queries using Gemini API
embedder = Embedder()
embeddings = embedder.embed_texts(queries)

# Save to disk
pickle.dump({
    "queries": queries,
    "embeddings": embeddings
}, open("data/precomputed_queries.pkl", "wb"))
```

**Benefit**: Tab 2 loads these from disk (0ms) instead of calling Gemini API (2s)

---

## Source Code (`src/app/`)

### 4. `config.py` (Configuration Management)
**Purpose**: Central configuration for API keys and model settings

**Key Variables**:
```python
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")  # From .env file
EMBED_MODEL_NAME = "models/text-embedding-004"  # Gemini embedding model
LLM_MODEL_NAME = "gemini-2.5-flash"  # Gemini LLM model
LLM_PROVIDER = "gemini"  # LLM provider
```

**Usage**: All modules import configuration from here

---

### 5. `embedder.py` (Embedding Generator)
**Purpose**: Wrapper for Google Gemini embedding API

**Main Class**: `Embedder`

**Key Methods**:
```python
class Embedder:
    def __init__(self, model_name="models/text-embedding-004"):
        self.model_name = model_name
        self.dim = 768  # Embedding dimension
        
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        # Embeds text using Gemini API
        # Returns 768D vectors
        # Includes retry logic for API failures
        # Adds delays every 5 requests to avoid rate limits
```

**Features**:
- Lazy loading (only initializes client when needed)
- Retry logic (3 attempts with exponential backoff)
- Rate limit handling (1s delay every 5 requests)
- Task-aware embedding (`task_type="retrieval_document"`)

---

### 6. `indexer.py` (FAISS Vector Store)
**Purpose**: Wrapper for FAISS index operations

**Main Class**: `FaissIndexer`

**Key Methods**:
```python
class FaissIndexer:
    def __init__(self, dim: int):
        # Creates IndexFlatL2 (L2 distance)
        self.index = faiss.IndexFlatL2(dim)
        
    def add(self, embeddings: List[List[float]]):
        # Adds vectors to index
        
    def search(self, query_vec: List[float], top_k: int):
        # Returns (distances, indexes) for top-k results
        
    def save(self, path: str):
        # Saves index to binary file
        
    def load(self, path: str):
        # Loads index from binary file
```

**Index Type**: `IndexFlatL2` - exact nearest neighbor search using Euclidean distance

---

### 7. `utils.py` (Utility Functions)
**Purpose**: Text processing utilities

**Functions**:

**1. Text Cleaning**:
```python
def clean_text(s: str) -> str:
    # Removes extra whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s
```

**2. Document ID Generation**:
```python
def make_doc_id(prefix="DOC") -> str:
    # Generates unique ID: "DOC_abc12345"
    return f"{prefix}_{uuid.uuid4().hex[:8]}"
```

**3. Text Chunking (IMPORTANT)**:
```python
def chunk_text(text: str, chunk_size: int, overlap: int):
    # Splits text into overlapping chunks
    # chunk_size: 300 characters
    # overlap: 50 characters (16.7%)
    # Returns list of text chunks
```

**Chunking Example**:
```
Text: "Machine learning is a field of AI that enables..."
Chunk 1: [0:300]   "Machine learning is..."
Chunk 2: [250:550] "...field of AI that..."  (50 char overlap)
Chunk 3: [500:800] "...enables systems..."
```

---

### 8. `ingest.py` (Document Ingestion)
**Purpose**: Load and process documents from files

**Functions**:

**1. Load Single Document**:
```python
def load_document(file_path: str) -> dict:
    # Supports .txt, .md, .pdf
    # Returns: {"text": "...", "source": "doc.txt", "meta": {...}}
```

**2. Chunk Document**:
```python
def chunk_document(doc: dict, chunk_size=300, overlap=50) -> List[dict]:
    # Splits document into chunks
    # Adds chunk_id to each chunk
    # Returns list of chunk dictionaries
```

**3. Ingest Directory**:
```python
def ingest_directory(dir_path: str) -> List[dict]:
    # Loads all documents from directory
    # Chunks each document
    # Returns flat list of all chunks
```

**Usage**: Called by `build_index_offline.py` to process documents

---

### 9. `generator.py` (LLM Answer Generator)
**Purpose**: Generate answers using Gemini LLM

**Main Class**: `Generator`

**Key Methods**:
```python
class Generator:
    def __init__(self, provider="gemini"):
        self.provider = provider
        
    def generate(self, query: str, hits: List[dict]) -> str:
        # Builds RAG prompt from retrieved passages
        # Calls Gemini 2.5 Flash
        # Returns generated answer
```

**RAG Prompt Template**:
```python
prompt = f"""You are a helpful assistant for a RAG system.

Your task:
1. Answer ONLY using the provided sources
2. If sources don't contain answer: "I cannot find this in the knowledge base"
3. Do NOT use general knowledge

Question: {query}

Sources:
{sources}

Answer:"""
```

**Multi-Provider Failover**:
- Primary: Gemini 2.5 Flash
- Fallback: Gemini Pro
- Ultimate: Display passages only (no LLM)

---

### 10. `retriever.py` (Retrieval Logic)
**Purpose**: Coordinate search between embedder and indexer

**Main Class**: `Retriever`

**Key Methods**:
```python
class Retriever:
    def __init__(self, indexer, embedder, docs_metadata):
        self.indexer = indexer
        self.embedder = embedder
        self.docs = docs_metadata
        
    def retrieve(self, query: str, top_k: int = 3) -> List[dict]:
        # 1. Embed query
        qvec = self.embedder.embed_texts([query])[0]
        
        # 2. Search FAISS
        distances, indexes = self.indexer.search(qvec, top_k)
        
        # 3. Attach metadata
        hits = []
        for dist, idx in zip(distances, indexes):
            hit = self.docs[idx].copy()
            hit['score'] = float(dist)
            hits.append(hit)
        
        return hits
```

**Returns**: List of retrieved chunks with metadata (text, source, score)

---

### 11. `reranker.py` (Optional Re-ranking)
**Purpose**: Re-rank retrieved results for better relevance

**Note**: Not actively used in current implementation

**Potential Use**: Could be used to re-order FAISS results using cross-encoder models

---

## Configuration Files

### 12. `.env` (Environment Variables)
**Purpose**: Store API keys securely

**Contents**:
```
GEMINI_API_KEY=AIzaSyDF5orPThRtPTzMQyTDAcAfu1OdR4KQgLA
EMBED_MODEL_NAME=models/text-embedding-004
```

**Security**: Never commit to Git (listed in .gitignore)

---

### 13. `requirements.txt` (Python Dependencies)
**Purpose**: List all required Python packages

**Contents**:
```
google-generativeai>=0.3.0
faiss-cpu
streamlit
PyPDF2
numpy
python-dotenv
```

**Install**: `pip install -r requirements.txt`

---

## Startup Scripts

### 14. `run.bat` (Windows Startup)
**Purpose**: One-command project launch on Windows

**Script**:
```batch
@echo off
call .venv\Scripts\activate
python build_index_offline.py
streamlit run app_simple.py
```

**Run**: Double-click `run.bat` or execute in terminal

---

### 15. `run.sh` (Linux/Mac Startup)
**Purpose**: One-command project launch on Unix systems

**Script**:
```bash
#!/bin/bash
source .venv/bin/activate
python build_index_offline.py
streamlit run app_simple.py
```

**Run**: `./run.sh` (make executable with `chmod +x run.sh`)

---

## Data Files (Generated)

### 16. `data/faiss_index.bin`
- **Type**: Binary file
- **Contents**: FAISS IndexFlatL2 with 768D vectors
- **Generated by**: `build_index_offline.py`
- **Size**: ~few KB (depends on number of chunks)

### 17. `data/docs_metadata.pkl`
- **Type**: Pickle file
- **Contents**: List of chunk dictionaries (text, source, chunk_id)
- **Generated by**: `build_index_offline.py`
- **Size**: ~few KB

### 18. `data/precomputed_queries.pkl`
- **Type**: Pickle file
- **Contents**: Dictionary with queries and their embeddings
- **Generated by**: `precompute_queries.py`
- **Size**: ~10 KB (5 queries × 768D)

### 19. `data/sample_embeddings.pkl`
- **Type**: Pickle file
- **Contents**: Sample embedding data (dimension, count)
- **Generated by**: `build_index_offline.py`
- **Purpose**: Metadata for verification

---

## Execution Flow

**1. Initial Setup**:
```
pip install -r requirements.txt
→ Installs google-generativeai, faiss-cpu, streamlit, etc.
```

**2. Build Index**:
```
python build_index_offline.py
→ Reads documents from data/
→ Chunks text (300 chars, 50 overlap)
→ Calls Gemini API to embed chunks
→ Builds FAISS index
→ Saves faiss_index.bin + docs_metadata.pkl
```

**3. Pre-compute Queries**:
```
python precompute_queries.py
→ Embeds 5 common queries via Gemini API
→ Saves precomputed_queries.pkl
```

**4. Launch Application**:
```
streamlit run app_simple.py
→ Loads index + metadata from disk
→ Starts web UI on localhost:8501
→ User can query via 3 tabs
```

**5. Query Processing (Tab 2 - Fastest)**:
```
User clicks "What is machine learning?"
→ Load pre-computed embedding from disk (0ms)
→ Search FAISS index
→ Return top-3 chunks
→ (Optional) Generate answer via Gemini LLM
```

**6. Query Processing (Tab 1 - Custom)**:
```
User types "Explain neural networks"
→ Call Gemini API to embed query (2s)
→ Search FAISS index
→ Return top-3 chunks
→ (Optional) Generate answer via Gemini LLM
```

**7. Document Upload (Tab 3)**:
```
User uploads document.txt + asks question
→ Chunk uploaded text (300 chars, 50 overlap)
→ Embed chunks via Gemini API
→ Create temporary FAISS index
→ Embed user question
→ Search temporary index
→ Return relevant chunks from uploaded doc only
```

---

## Key Design Patterns

**1. Lazy Loading**:
- Embedder only initializes Gemini client when first used
- FAISS index loaded once and cached via `@st.cache_resource`
- LLM client only created if "Use Gemini LLM" is enabled

**2. Pre-computation**:
- Common queries embedded offline
- Stored on disk
- Loaded instantly at runtime (zero-model inference)

**3. Separation of Concerns**:
- `embedder.py` - Only embedding logic
- `indexer.py` - Only FAISS operations
- `generator.py` - Only LLM calls
- `retriever.py` - Coordinates embedding + search

**4. Error Handling**:
- Retry logic with exponential backoff (embedder)
- Fallback to hash embeddings on API failure
- Multi-provider LLM fallback (Gemini → OpenAI → No LLM)

**5. Memory Optimization**:
- Pre-computed queries avoid loading 200MB model
- Temporary indexes for uploads (don't pollute main index)
- Streamlit caching prevents redundant loads
