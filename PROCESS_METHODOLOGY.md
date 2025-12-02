# Topic-Driven RAG- Complete Process Methodology
## From Input to Output: Step-by-Step Documentation

---

## 📋 Table of Contents
1. [System Overview](#system-overview)
2. [Phase 1: Offline Index Building](#phase-1-offline-index-building)
3. [Phase 2: Query Pre-computation](#phase-2-query-pre-computation)
4. [Phase 3: Runtime Query Processing](#phase-3-runtime-query-processing)
5. [Phase 4: Answer Generation](#phase-4-answer-generation)
6. [Complete Data Flow Diagram](#complete-data-flow-diagram)
7. [Technical Architecture](#technical-architecture)

---

## 🎯 System Overview

This RAG (Retrieval-Augmented Generation) system enables intelligent question-answering by combining:
- **Semantic Search**: Finding relevant information from documents
- **AI Generation**: Creating accurate answers using Google Gemini
- **Hybrid Approach**: Using knowledge base when available, general knowledge when needed

**Input**: User question (text query or uploaded document)  
**Output**: AI-generated answer with source citations and confidence score

---

## 📊 Phase 1: Offline Index Building

**Purpose**: Convert documents into searchable vector database (one-time setup)

### Step 1.1: Document Ingestion
```
INPUT: Raw documents in data/sample_docs/
       ├── document1.pdf
       ├── document2.txt
       └── document3.md

PROCESS: ingest.py → ingest_folder()
         ↓
         For each document:
         1. Detect file type (.pdf, .txt, .md)
         2. Extract text:
            - PDF: PyPDF2.PdfReader → extract_text()
            - TXT/MD: Read with UTF-8 encoding
         3. Clean text: Remove extra whitespace
         4. Generate unique doc_id: "DOC_a3f9b2c1"

OUTPUT: Raw text strings per document
        Example: "Machine learning is a subset of artificial intelligence..."
```

**Code Location**: `src/app/ingest.py`  
**Functions**: `extract_text_from_pdf()`, `read_text_file()`, `ingest_folder()`

---

### Step 1.2: Text Chunking
```
INPUT: Raw document text (full document as single string)

PROCESS: utils.py → chunk_text(text, chunk_size=300, overlap=50)
         ↓
         Character-based sliding window:
         1. Start at position 0
         2. Extract chunk_size (300) characters
         3. Move forward by (chunk_size - overlap) = 250 chars
         4. Repeat until end of document
         5. Strip whitespace from each chunk

EXAMPLE:
         Document: "Machine learning is a subset of AI. It uses algorithms 
                    to learn from data. Deep learning uses neural networks..."
         
         Chunk 1 [0:300]:    "Machine learning is a subset of AI. It uses..."
         Chunk 2 [250:550]:  "...uses algorithms to learn from data. Deep..."
                              ↑ 50-char overlap ensures context continuity
         Chunk 3 [500:800]:  "...Deep learning uses neural networks..."

OUTPUT: List of text chunks
        [{
          "doc_id": "DOC_a3f9b2c1",
          "source": "document1.pdf",
          "chunk_id": "DOC_a3f9b2c1_chunk_0",
          "text": "Machine learning is a subset...",
          "meta": {"page": 0}
        }, ...]
```

**Code Location**: `src/app/utils.py`  
**Function**: `chunk_text(text, chunk_size, overlap)`

**Why Overlap?**: Ensures important context at chunk boundaries isn't lost

---

### Step 1.3: Embedding Generation
```
INPUT: List of text chunks (strings)
       Example: ["Machine learning is...", "Deep learning uses...", ...]

PROCESS: embedder.py → Embedder.embed_texts()
         ↓
         For each chunk:
         1. Initialize Google Gemini client
         2. Call genai.embed_content():
            - model: "models/text-embedding-004"
            - task_type: "retrieval_document"
            - content: chunk text
         3. Receive 768-dimensional vector
         4. Rate limiting: 1-second delay every 5 requests
         5. Retry logic: 3 attempts with exponential backoff

EXAMPLE:
         Input:  "Machine learning is a subset of AI"
         Output: [0.023, -0.451, 0.892, ..., 0.156]  # 768 numbers
                  ↑ Each number represents semantic meaning

OUTPUT: List of 768-dimensional vectors (one per chunk)
        [[0.023, -0.451, ...], [0.891, 0.234, ...], ...]
```

**Code Location**: `src/app/embedder.py`  
**Class**: `Embedder`  
**API**: Google Gemini `text-embedding-004` (FREE, 768 dimensions)

**Key Concept**: Similar text chunks have similar vectors (cosine similarity)

---

### Step 1.4: FAISS Index Building
```
INPUT: List of 768D vectors (numpy arrays)

PROCESS: indexer.py → FaissIndexer.add()
         ↓
         1. Convert to float32 numpy array: np.array(vectors).astype("float32")
         2. Initialize FAISS index: faiss.IndexFlatL2(dim=768)
            - IndexFlatL2: L2 distance (Euclidean)
            - Flat: Exact search (no approximation)
         3. Add vectors: index.add(arr)
         4. Build internal data structure for fast search

TECHNICAL DETAILS:
         Index Type: IndexFlatL2
         Distance Metric: L2 (Euclidean distance)
         Formula: distance = sqrt(Σ(query[i] - vector[i])²)
         Lower distance = Higher similarity

OUTPUT: FAISS index object in memory
        Supports: search(query_vector, top_k) → returns k nearest neighbors
```

**Code Location**: `src/app/indexer.py`  
**Class**: `FaissIndexer`  
**Library**: FAISS (Facebook AI Similarity Search)

---

### Step 1.5: Data Persistence
```
INPUT: 
       1. FAISS index (in-memory object)
       2. Document chunks metadata (list of dicts)
       3. Embedding vectors (list of lists)

PROCESS: build_index_offline.py → Save to disk
         ↓
         1. Serialize chunks metadata:
            pickle.dump(docs, 'data/docs_metadata.pkl')
         
         2. Save FAISS index:
            faiss.write_index(index, 'data/faiss_index.bin')
         
         3. Save embeddings metadata:
            pickle.dump({'vectors': vectors, 'dim': 768}, 
                       'data/sample_embeddings.pkl')

OUTPUT: Three persistent files
        ├── data/docs_metadata.pkl      # Chunk text + metadata
        ├── data/faiss_index.bin        # Vector index for search
        └── data/sample_embeddings.pkl  # Embeddings + dimension info
```

**Code Location**: `build_index_offline.py`  
**Storage Format**: Pickle (Python serialization) + FAISS binary

**File Sizes** (example):
- `docs_metadata.pkl`: ~50 KB (100 chunks)
- `faiss_index.bin`: ~300 KB (768D × 100 vectors)
- `sample_embeddings.pkl`: ~300 KB (raw vectors)

---

## 🔍 Phase 2: Query Pre-computation

**Purpose**: Pre-embed common queries to eliminate runtime latency

### Step 2.1: Query Definition
```
INPUT: List of common questions (strings)

PROCESS: precompute_queries.py
         ↓
         Define frequently asked questions:
         queries = [
             "what is machine learning?",
             "explain supervised learning",
             "what is deep learning?",
             "tell me about neural networks",
             "what are the types of machine learning?"
         ]

OUTPUT: 5 predefined queries
```

---

### Step 2.2: Query Embedding
```
INPUT: List of query strings

PROCESS: embedder.py → embed_texts()
         ↓
         For each query:
         1. Call Gemini API: genai.embed_content()
         2. task_type: "retrieval_query" (optimized for search)
         3. Receive 768D vector
         4. Store in dictionary: {query: vector}

EXAMPLE:
         Query: "what is machine learning?"
         Vector: [0.234, -0.567, 0.891, ...]  # 768 dimensions

OUTPUT: Dictionary mapping queries to vectors
        {
          "what is machine learning?": [0.234, -0.567, ...],
          "explain supervised learning": [0.456, 0.123, ...],
          ...
        }
```

---

### Step 2.3: Save Pre-computed Embeddings
```
INPUT: Dictionary {query_string: embedding_vector}

PROCESS: precompute_queries.py
         ↓
         pickle.dump(embeddings_dict, 'data/precomputed_queries.pkl')

OUTPUT: data/precomputed_queries.pkl
        Contains: 5 queries with 768D vectors each
        Benefit: Zero API latency when user selects these queries
```

**Code Location**: `precompute_queries.py`  
**File**: `data/precomputed_queries.pkl`

**Performance Gain**:
- Without pre-computation: ~500ms (API call)
- With pre-computation: ~1ms (disk read)

---

## 🚀 Phase 3: Runtime Query Processing

**Purpose**: Process user queries in real-time through the Streamlit interface

### Step 3.1: Application Initialization
```
STARTUP: streamlit run app_simple.py
         ↓
         1. Load environment variables:
            GEMINI_API_KEY = "AIzaSyDF5orPThRtPTzMQyTDAcAfu1OdR4KQgLA"
         
         2. Import dependencies:
            - streamlit, pickle, numpy
            - app.indexer, app.embedder
         
         3. Configure Streamlit:
            st.set_page_config(title="RAG System", icon="🔍")
         
         4. Load cached data (@st.cache_resource):
            a. docs = pickle.load('data/docs_metadata.pkl')         # 100 chunks
            b. emb_data = pickle.load('data/sample_embeddings.pkl') # 768D info
            c. indexer = FaissIndexer(dim=768)
               indexer.load('data/faiss_index.bin')                # FAISS index
            d. precomputed = pickle.load('data/precomputed_queries.pkl') # 5 queries

OUTPUT: Ready application with loaded index
        Server running: http://localhost:8501
```

**Code Location**: `app_simple.py` (lines 1-40)

---

### Step 3.2: User Input Selection

The system supports **3 input methods**:

#### **Tab 1: Custom Question**
```
USER INPUT: Free-text question
            Example: "How does neural network training work?"

PROCESS:
         1. User types question in text input
         2. Clicks "🔍 Search" button
         3. selected = custom_query
         4. query_embedding = None (will be computed later)

OUTPUT: selected = "How does neural network training work?"
        query_embedding = None
```

#### **Tab 2: Pre-computed Query**
```
USER INPUT: Click on one of 5 pre-computed query buttons

PROCESS:
         1. User clicks button: "🔍 What Is Machine Learning?"
         2. selected = "what is machine learning?"
         3. query_embedding = precomputed_queries["what is machine learning?"]
            # Directly load 768D vector from memory (no API call)

OUTPUT: selected = "what is machine learning?"
        query_embedding = [0.234, -0.567, ...]  # 768D vector
```

#### **Tab 3: Document Upload**
```
USER INPUT: 
         1. Upload file (PDF/TXT/MD)
         2. Enter question about the document

PROCESS:
         Step 3.3.1: File Upload & Processing
         ↓
         if file.type == "application/pdf":
             # Extract PDF text
             pdf_reader = PyPDF2.PdfReader(io.BytesIO(file.read()))
             file_text = ""
             for page in pdf_reader.pages:
                 file_text += page.extract_text() or ""
         else:
             # Read text file
             file_text = file.read().decode('utf-8')
         
         Step 3.3.2: Chunk Uploaded Document
         ↓
         chunks = chunk_text(file_text, chunk_size=300, overlap=50)
         # Limit to 10 chunks to avoid rate limits
         
         Step 3.3.3: Embed Chunks
         ↓
         embedder = Embedder()
         chunk_embeddings = embedder.embed_texts(chunks)  # 10 × 768D vectors
         query_vec = embedder.embed_texts([upload_query])[0]  # 1 × 768D
         
         Step 3.3.4: Create Temporary Index
         ↓
         temp_indexer = FaissIndexer(dim=768)
         temp_indexer.add(chunk_embeddings)
         
         Step 3.3.5: Search Within Document
         ↓
         distances, indexes = temp_indexer.search(query_vec, top_k=3)

OUTPUT: Top 3 relevant chunks from uploaded document
        [continues to Phase 4]
```

**Code Location**: `app_simple.py` (lines 56-224)

---

### Step 3.3: Query Embedding (Tab 1 & Tab 2 only)

#### **For Tab 1 (Custom Query)**
```
INPUT: selected = "How does neural network training work?"
       query_embedding = None

PROCESS:
         1. Initialize embedder: embedder = Embedder()
         2. Call Gemini API:
            qvec = embedder.embed_texts([selected])[0]
            ↓
            genai.embed_content(
                model="models/text-embedding-004",
                content="How does neural network training work?",
                task_type="retrieval_query"  # Optimized for search
            )
         3. Receive 768D vector

OUTPUT: qvec = [0.456, -0.234, 0.789, ...]  # 768 dimensions
        Time: ~500ms (API call)
```

#### **For Tab 2 (Pre-computed)**
```
INPUT: query_embedding = [0.234, -0.567, ...]  # Already computed

PROCESS: 
         qvec = query_embedding  # Direct assignment (no API call)

OUTPUT: qvec = [0.234, -0.567, ...]
        Time: <1ms (in-memory)
```

**Code Location**: `app_simple.py` (lines 232-242)

---

### Step 3.4: Vector Similarity Search
```
INPUT: 
       - qvec: Query vector [768 dimensions]
       - indexer: Loaded FAISS index (100 document vectors)
       - top_k: Number of results (default=3)

PROCESS: indexer.search(qvec, top_k=3)
         ↓
         1. Convert query to float32: np.array([qvec]).astype("float32")
         
         2. FAISS performs L2 distance calculation:
            For each of 100 document vectors:
                distance = sqrt(Σ(qvec[i] - doc_vec[i])²)
         
         3. Sort by distance (ascending):
            Lowest distance = Most similar
         
         4. Return top 3 results:
            D = [2.34, 3.67, 4.12]      # Distances
            I = [45, 78, 12]             # Indexes in original array

EXAMPLE:
         Query: "What is machine learning?"
         
         Search Results:
         Index 45, Distance 2.34 → docs[45] = "Machine learning is a subset..."
         Index 78, Distance 3.67 → docs[78] = "ML algorithms learn from data..."
         Index 12, Distance 4.12 → docs[12] = "Supervised learning uses labeled..."

OUTPUT: 
         distances = [2.34, 3.67, 4.12]
         indexes = [45, 78, 12]
```

**Code Location**: `src/app/indexer.py` → `search()`  
**Algorithm**: Exact L2 distance (brute-force for 100 vectors)

**Performance**: ~1ms for 100 vectors (fast enough without approximation)

---

### Step 3.5: Retrieve Metadata
```
INPUT:
       - indexes = [45, 78, 12]
       - distances = [2.34, 3.67, 4.12]
       - docs = loaded metadata (100 chunks)

PROCESS:
         hits = []
         for dist, idx in zip(distances, indexes):
             hit = docs[idx].copy()  # Get chunk metadata
             hit['score'] = float(dist)  # Add relevance score
             hits.append(hit)

OUTPUT: hits = [
         {
           "doc_id": "DOC_a3f9b2c1",
           "source": "ml_fundamentals.pdf",
           "chunk_id": "DOC_a3f9b2c1_chunk_45",
           "text": "Machine learning is a subset of artificial intelligence...",
           "meta": {"page": 2},
           "score": 2.34  # Lower = more relevant
         },
         {
           "source": "deep_learning.txt",
           "chunk_id": "DOC_f7e2d9a8_chunk_78",
           "text": "ML algorithms learn from data through pattern recognition...",
           "score": 3.67
         },
         {
           "source": "supervised_learning.md",
           "chunk_id": "DOC_c4b8e1f3_chunk_12",
           "text": "Supervised learning uses labeled training data...",
           "score": 4.12
         }
       ]
```

**Code Location**: `app_simple.py` (lines 248-253)

---

## 🤖 Phase 4: Answer Generation

**Purpose**: Generate AI-powered answer using retrieved sources

### Step 4.1: Source Formatting
```
INPUT: hits = [{source, chunk_id, text, score}, ...]

PROCESS: Format sources for LLM prompt
         ↓
         sources_formatted = ""
         for i, h in enumerate(hits, 1):
             sources_formatted += f"""
[Source {i}]
File: {h['source']}
Chunk ID: {h['chunk_id']}
Relevance Score: {h['score']}
Content:
{h['text']}
---"""

OUTPUT: sources_formatted = """
[Source 1]
File: ml_fundamentals.pdf
Chunk ID: DOC_a3f9b2c1_chunk_45
Relevance Score: 2.34
Content:
Machine learning is a subset of artificial intelligence that enables 
systems to learn and improve from experience without being explicitly 
programmed. It focuses on developing computer programs that can access 
data and use it to learn for themselves.
---

[Source 2]
File: deep_learning.txt
Chunk ID: DOC_f7e2d9a8_chunk_78
Relevance Score: 3.67
Content:
ML algorithms learn from data through pattern recognition and statistical 
analysis. The training process involves feeding data to the algorithm, 
which adjusts its internal parameters to minimize prediction errors.
---

[Source 3]
File: supervised_learning.md
Chunk ID: DOC_c4b8e1f3_chunk_12
Relevance Score: 4.12
Content:
Supervised learning uses labeled training data where each example 
is paired with the correct output. The algorithm learns to map inputs 
to outputs by finding patterns in the labeled examples.
---
"""
```

**Code Location**: `app_simple.py` (lines 260-263)

---

### Step 4.2: Prompt Construction
```
INPUT:
       - selected = "What is machine learning?"
       - sources_formatted = [formatted sources from Step 4.1]

PROCESS: Build RAG prompt
         ↓
         prompt = f"""You are an expert AI assistant for a RAG system.

**ANSWER STRATEGY:**
1. **First**, check if the provided sources below contain relevant information
2. **If sources are relevant**: Answer using ONLY the information from sources 
   and cite them inline: [Source 1] or [Source 2]
3. **If sources are NOT relevant**: Answer using your general knowledge and 
   state: "[Note: Answer from general knowledge as the knowledge base doesn't 
   contain this information]"

**ANSWER QUALITY GUIDELINES:**
- Be concise and direct (2-3 sentences maximum unless more detail needed)
- Use clear, professional language
- Use bullet points or numbered lists for multi-part answers
- Provide confidence level at end: [Confidence: High/Medium/Low]
  - High: Information directly from sources OR well-established general knowledge
  - Medium: Partial information from sources OR less certain general knowledge
  - Low: Limited information available

**Question:**
What is machine learning?

**Sources from Knowledge Base:**
[Source 1]
File: ml_fundamentals.pdf
Chunk ID: DOC_a3f9b2c1_chunk_45
Relevance Score: 2.34
Content:
Machine learning is a subset of artificial intelligence that enables 
systems to learn and improve from experience without being explicitly 
programmed...
---

[Source 2]
...

**Your Answer:**
"""

OUTPUT: Complete prompt ready for LLM
        Length: ~1000-2000 characters
```

**Code Location**: `app_simple.py` (lines 265-286)

---

### Step 4.3: LLM API Call
```
INPUT: prompt (constructed in Step 4.2)

PROCESS: Call Google Gemini API
         ↓
         1. Import and configure:
            import google.generativeai as genai
            genai.configure(api_key="AIzaSyDF5orPThRtPTzMQyTDAcAfu1OdR4KQgLA")
         
         2. Set generation configuration:
            generation_config = {
                "temperature": 0.1,           # Low = factual, deterministic
                "top_p": 0.9,                # Nucleus sampling
                "max_output_tokens": 512     # Maximum response length
            }
         
         3. Initialize model:
            model = genai.GenerativeModel(
                "gemini-2.5-flash",
                generation_config=generation_config
            )
         
         4. Generate response:
            response = model.generate_content(prompt)
         
         5. Extract text:
            answer = response.text

TECHNICAL DETAILS:
         Model: gemini-2.5-flash (Google's latest fast model)
         Temperature: 0.1 (very low for factual accuracy)
         - 0.0 = Deterministic, repeatable
         - 1.0 = Creative, varied
         Top-p: 0.9 (nucleus sampling - considers top 90% probability mass)
         Tokens: 512 max (approximately 380 words)

OUTPUT: Generated answer text
        Example: "Machine learning is a subset of artificial intelligence 
        that enables systems to learn and improve from experience without 
        being explicitly programmed [Source 1]. It focuses on developing 
        algorithms that can access data and learn patterns through statistical 
        analysis [Source 2]. The training process involves feeding data to 
        adjust internal parameters for improved predictions [Source 2].
        
        [Confidence: High]"
```

**Code Location**: `app_simple.py` (lines 288-296)  
**API**: Google Gemini 2.5 Flash  
**Cost**: FREE (within quota limits)

**Response Time**: ~1-3 seconds

---

### Step 4.4: Answer Display
```
INPUT: Generated answer text

PROCESS: Render in Streamlit UI
         ↓
         with st.expander("🤖 AI Answer", expanded=True):
             st.markdown(response.text)

OUTPUT: Formatted answer in expandable section
        - Markdown rendering (bold, bullets, etc.)
        - Source citations as [Source 1], [Source 2]
        - Confidence score at bottom
```

**Code Location**: `app_simple.py` (lines 255-297)

---

### Step 4.5: Retrieved Passages Display
```
INPUT: hits = [{source, text, score}, ...]

PROCESS: Display each source passage
         ↓
         st.subheader("📄 Retrieved Passages")
         for i, hit in enumerate(hits, 1):
             with st.expander(f"**{i}. {hit['source']}**", expanded=(i==1)):
                 if show_scores:
                     st.caption(f"Score: {hit['score']:.4f}")
                 st.write(hit['text'])

OUTPUT: Expandable sections showing:
        1. ml_fundamentals.pdf                  [Expanded by default]
           Score: 2.34
           "Machine learning is a subset of artificial intelligence..."
        
        2. deep_learning.txt                    [Collapsed]
           Score: 3.67
           "ML algorithms learn from data through pattern recognition..."
        
        3. supervised_learning.md               [Collapsed]
           Score: 4.12
           "Supervised learning uses labeled training data..."
```

**Code Location**: `app_simple.py` (lines 299-305)

---

## 📊 Complete Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    OFFLINE PHASE (One-time)                      │
└─────────────────────────────────────────────────────────────────┘

 [PDF/TXT/MD Files]
         ↓
   ┌─────────┐
   │ Ingest  │  Extract & Clean Text
   └────┬────┘
        ↓
   ┌─────────┐
   │  Chunk  │  Split into 300-char pieces (50 overlap)
   └────┬────┘
        ↓
   ┌─────────┐
   │  Embed  │  Gemini API → 768D vectors
   └────┬────┘
        ↓
   ┌─────────┐
   │  Index  │  FAISS IndexFlatL2
   └────┬────┘
        ↓
   ┌─────────┐
   │  Save   │  → faiss_index.bin
   └─────────┘  → docs_metadata.pkl
                → sample_embeddings.pkl

┌─────────────────────────────────────────────────────────────────┐
│                    RUNTIME PHASE (Per Query)                     │
└─────────────────────────────────────────────────────────────────┘

 [User Question]
         ↓
   ┌──────────────┐
   │ Input Method │  Tab 1: Custom → Embed query
   └──────┬───────┘  Tab 2: Pre-computed → Load embedding
          │          Tab 3: Upload → Process document
          ↓
   ┌─────────┐
   │  Embed  │  Query → 768D vector (if needed)
   └────┬────┘
        ↓
   ┌─────────┐
   │ Search  │  FAISS L2 distance → Top K results
   └────┬────┘
        ↓
   ┌─────────┐
   │Retrieve │  Get chunk text + metadata
   └────┬────┘
        ↓
   ┌─────────┐
   │ Format  │  Build RAG prompt with sources
   └────┬────┘
        ↓
   ┌─────────┐
   │Generate │  Gemini 2.5 Flash → AI answer
   └────┬────┘
        ↓
   ┌─────────┐
   │ Display │  Answer + Citations + Sources
   └─────────┘

[User sees final answer with confidence score]
```

---

## 🏗️ Technical Architecture

### **Component Interaction Diagram**

```
┌──────────────────────────────────────────────────────────────────┐
│                        STREAMLIT UI                               │
│  ┌───────────┐  ┌───────────┐  ┌──────────────┐                 │
│  │   Tab 1   │  │   Tab 2   │  │    Tab 3     │                 │
│  │  Custom   │  │Pre-computed│  │Upload Document│                │
│  └─────┬─────┘  └─────┬─────┘  └──────┬───────┘                 │
└────────┼──────────────┼────────────────┼──────────────────────────┘
         │              │                │
         └──────────────┴────────────────┘
                        ↓
         ┌──────────────────────────────┐
         │     QUERY PROCESSING          │
         │  (app_simple.py)              │
         └──────────┬───────────────────┘
                    ↓
         ┌──────────────────────────────┐
         │       EMBEDDER                │
         │  (Google Gemini API)          │
         │  - text-embedding-004         │
         │  - 768 dimensions             │
         └──────────┬───────────────────┘
                    ↓
         ┌──────────────────────────────┐
         │    FAISS INDEXER              │
         │  - IndexFlatL2                │
         │  - L2 distance search         │
         │  - Top K retrieval            │
         └──────────┬───────────────────┘
                    ↓
         ┌──────────────────────────────┐
         │   RETRIEVED CHUNKS            │
         │  [{text, source, score}...]   │
         └──────────┬───────────────────┘
                    ↓
         ┌──────────────────────────────┐
         │      LLM GENERATOR            │
         │  (Google Gemini 2.5 Flash)    │
         │  - Prompt engineering         │
         │  - RAG strategy               │
         │  - Confidence scoring         │
         └──────────┬───────────────────┘
                    ↓
         ┌──────────────────────────────┐
         │     FINAL ANSWER              │
         │  - AI response                │
         │  - Source citations           │
         │  - Confidence level           │
         │  - Retrieved passages         │
         └──────────────────────────────┘
```

---

### **Technology Stack**

| Layer | Technology | Purpose | Configuration |
|-------|-----------|---------|--------------|
| **UI** | Streamlit 1.x | Web interface | 3-tab layout, real-time updates |
| **Embedding** | Google Gemini `text-embedding-004` | Text → 768D vectors | `task_type="retrieval_document"` |
| **Vector DB** | FAISS `IndexFlatL2` | Similarity search | L2 distance, exact search |
| **LLM** | Google Gemini `2.5-flash` | Answer generation | `temp=0.1`, `top_p=0.9` |
| **PDF Parser** | PyPDF2 | PDF text extraction | Page-by-page extraction |
| **Chunking** | Custom | Text splitting | 300 chars, 50 overlap |
| **Storage** | Pickle + Binary | Persistence | `.pkl` + `.bin` files |
| **Language** | Python 3.14 | Core language | Virtual environment |

---

### **File Structure & Responsibilities**

```
Text Analytics/
│
├── app_simple.py              # Main Streamlit UI (319 lines)
│   └── Handles: User input, display, orchestration
│
├── build_index_offline.py     # Index builder (41 lines)
│   └── Handles: One-time index creation
│
├── precompute_queries.py      # Query pre-computation (29 lines)
│   └── Handles: Pre-embed common queries
│
├── src/app/
│   ├── config.py              # Configuration (30 lines)
│   │   └── Handles: Settings, API keys, paths
│   │
│   ├── embedder.py            # Embedding generator (58 lines)
│   │   └── Handles: Text → 768D vectors (Gemini API)
│   │
│   ├── generator.py           # LLM wrapper (110 lines)
│   │   └── Handles: RAG prompt + answer generation
│   │
│   ├── indexer.py             # FAISS wrapper (26 lines)
│   │   └── Handles: Vector search, save/load
│   │
│   ├── ingest.py              # Document loader (44 lines)
│   │   └── Handles: PDF/TXT extraction, metadata
│   │
│   └── utils.py               # Utilities (32 lines)
│       └── Handles: Chunking, cleaning, ID generation
│
└── data/
    ├── docs_metadata.pkl      # Chunk metadata (100 chunks)
    ├── faiss_index.bin        # Vector index (100 × 768D)
    ├── sample_embeddings.pkl  # Embedding info
    └── precomputed_queries.pkl # 5 pre-embedded queries
```

---

## 📈 Performance Metrics

### **Index Building (Offline)**
| Step | Time | API Calls |
|------|------|-----------|
| Ingest 10 documents | ~100ms | 0 |
| Chunk into 100 pieces | ~10ms | 0 |
| Embed 100 chunks | ~50s | 100 |
| Build FAISS index | ~5ms | 0 |
| Save to disk | ~50ms | 0 |
| **Total** | **~51s** | **100** |

### **Query Processing (Runtime)**

**Tab 1 - Custom Query:**
| Step | Time | API Calls |
|------|------|-----------|
| User types query | 0ms | 0 |
| Embed query | 500ms | 1 |
| FAISS search | 1ms | 0 |
| Retrieve metadata | <1ms | 0 |
| Generate answer | 2000ms | 1 |
| Display | 10ms | 0 |
| **Total** | **~2.5s** | **2** |

**Tab 2 - Pre-computed Query:**
| Step | Time | API Calls |
|------|------|-----------|
| User clicks button | 0ms | 0 |
| Load embedding | <1ms | 0 |
| FAISS search | 1ms | 0 |
| Retrieve metadata | <1ms | 0 |
| Generate answer | 2000ms | 1 |
| Display | 10ms | 0 |
| **Total** | **~2s** | **1** |

**Tab 3 - Upload Document (10 chunks):**
| Step | Time | API Calls |
|------|------|-----------|
| Upload & extract PDF | 100ms | 0 |
| Chunk document | 5ms | 0 |
| Embed 10 chunks | 5s | 10 |
| Embed query | 500ms | 1 |
| Build temp index | 2ms | 0 |
| Search | 1ms | 0 |
| Generate answer | 2000ms | 1 |
| **Total** | **~7.6s** | **12** |

### **Resource Usage**
- **Memory**: ~500 MB (loaded index + Streamlit)
- **Disk**: ~1 MB (index files)
- **API Quota**: ~500 requests/day (free tier)

---

## 🔄 Complete Example Walkthrough

### **Scenario**: User asks "What is machine learning?"

```
STEP 1: User Input
        ├── Opens: http://localhost:8501
        ├── Selects: Tab 2 (Pre-computed queries)
        └── Clicks: "🔍 What Is Machine Learning?"
        
        Time: 0ms
        API Calls: 0

───────────────────────────────────────────────────────────

STEP 2: Load Pre-computed Embedding
        ├── selected = "what is machine learning?"
        ├── query_embedding = precomputed_queries[selected]
        └── qvec = [0.234, -0.567, 0.891, ..., 0.123]  # 768D
        
        Time: <1ms
        API Calls: 0

───────────────────────────────────────────────────────────

STEP 3: FAISS Vector Search
        ├── indexer.search(qvec, top_k=3)
        ├── Calculate L2 distance for 100 vectors
        ├── Sort by distance (ascending)
        └── Return: distances=[2.34, 3.67, 4.12], indexes=[45, 78, 12]
        
        Time: 1ms
        API Calls: 0

───────────────────────────────────────────────────────────

STEP 4: Retrieve Chunk Metadata
        ├── hits[0] = docs[45] = {
        │     "source": "ml_fundamentals.pdf",
        │     "chunk_id": "DOC_a3f9b2c1_chunk_45",
        │     "text": "Machine learning is a subset of AI...",
        │     "score": 2.34
        │   }
        ├── hits[1] = docs[78] = {...}
        └── hits[2] = docs[12] = {...}
        
        Time: <1ms
        API Calls: 0

───────────────────────────────────────────────────────────

STEP 5: Format Sources
        └── sources_formatted = """
            [Source 1]
            File: ml_fundamentals.pdf
            Chunk ID: DOC_a3f9b2c1_chunk_45
            Relevance Score: 2.34
            Content: Machine learning is a subset of AI...
            ---
            [Source 2]
            ...
            """
        
        Time: <1ms
        API Calls: 0

───────────────────────────────────────────────────────────

STEP 6: Build RAG Prompt
        └── prompt = """You are an expert AI assistant...
            
            **Question:** what is machine learning?
            
            **Sources from Knowledge Base:**
            [Source 1]
            File: ml_fundamentals.pdf
            ...
            
            **Your Answer:**"""
        
        Time: <1ms
        API Calls: 0

───────────────────────────────────────────────────────────

STEP 7: Generate Answer with Gemini
        ├── genai.configure(api_key="AIzaSy...")
        ├── model = GenerativeModel("gemini-2.5-flash")
        ├── response = model.generate_content(prompt)
        └── answer = "Machine learning is a subset of artificial 
            intelligence that enables systems to learn and improve 
            from experience without being explicitly programmed 
            [Source 1]. It focuses on developing algorithms that 
            can access data and learn patterns through statistical 
            analysis [Source 2].
            
            [Confidence: High]"
        
        Time: 2000ms
        API Calls: 1

───────────────────────────────────────────────────────────

STEP 8: Display Results
        ├── 🤖 AI Answer (expanded)
        │   └── "Machine learning is a subset of artificial 
        │       intelligence that enables systems to learn..."
        │       [Source 1] [Source 2]
        │       [Confidence: High]
        │
        └── 📄 Retrieved Passages
            ├── 1. ml_fundamentals.pdf ★ (expanded)
            │   Score: 2.34
            │   "Machine learning is a subset of AI..."
            │
            ├── 2. deep_learning.txt (collapsed)
            │   Score: 3.67
            │
            └── 3. supervised_learning.md (collapsed)
                Score: 4.12
        
        Time: 10ms
        API Calls: 0

───────────────────────────────────────────────────────────

TOTAL TIME: ~2 seconds
TOTAL API CALLS: 1 (only LLM generation)
```

---

## 🎯 Key Design Decisions

### **1. Character-Based Chunking (300 chars, 50 overlap)**
- **Why**: Simple, predictable, language-agnostic
- **Alternative**: Sentence-based (requires NLP parsing)
- **Trade-off**: May split sentences, but ensures consistent chunk sizes

### **2. Pre-computed Queries**
- **Why**: Eliminate embedding latency for common questions
- **Benefit**: 500ms faster response time
- **Trade-off**: Limited to predefined queries

### **3. FAISS IndexFlatL2 (Exact Search)**
- **Why**: Small dataset (100 vectors) doesn't need approximation
- **Alternative**: IndexIVFFlat (for 1M+ vectors)
- **Trade-off**: Won't scale to millions of documents

### **4. Google Gemini API (FREE)**
- **Why**: No cost, high quality embeddings + LLM
- **Benefit**: 768D embeddings, state-of-art LLM
- **Trade-off**: API quota limits, requires internet

### **5. Temperature 0.1 (Very Low)**
- **Why**: Factual accuracy, deterministic responses
- **Alternative**: Higher temps for creative tasks
- **Trade-off**: Less varied, more repetitive

### **6. Hybrid RAG Strategy**
- **Why**: Answer from sources when available, general knowledge otherwise
- **Benefit**: No "I don't know" dead ends
- **Trade-off**: May provide unsourced information

---

## 📚 References & Resources

### **Technologies Used**
- **FAISS**: https://github.com/facebookresearch/faiss
- **Streamlit**: https://streamlit.io/
- **Google Gemini**: https://ai.google.dev/
- **PyPDF2**: https://pypdf2.readthedocs.io/

### **Research Papers**
- RAG: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (Lewis et al., 2020)
- Dense Retrieval: "Dense Passage Retrieval for Open-Domain Question Answering" (Karpukhin et al., 2020)

### **API Documentation**
- Gemini Embeddings: https://ai.google.dev/docs/embeddings
- Gemini Generation: https://ai.google.dev/docs/gemini_api

---

## 🎓 Summary

This RAG system implements a complete pipeline from document ingestion to intelligent question-answering:

1. **Offline**: Documents → Chunks → Embeddings → FAISS Index
2. **Runtime**: Query → Embed → Search → Retrieve → Generate → Display

**Key Features**:
- ✅ 3 input methods (custom, pre-computed, upload)
- ✅ PDF/TXT/MD support
- ✅ Semantic search with FAISS
- ✅ AI answer generation with Gemini
- ✅ Source citations and confidence scores
- ✅ Hybrid strategy (knowledge base + general knowledge)
- ✅ 100% FREE (Google Gemini API)

**Performance**: ~2 seconds per query, <1MB storage, 500MB memory

**Use Cases**: Document Q&A, knowledge base search, research assistant, customer support

---

*End of Process Methodology Report*
