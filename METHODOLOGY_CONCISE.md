# RAG System - Process Methodology

## Overview

**System**: Retrieval-Augmented Generation (RAG) for intelligent question-answering  
**Input**: User questions or uploaded documents  
**Output**: AI-generated answers with source citations

---

## Architecture

### Technology Stack
- **Embeddings**: Google Gemini text-embedding-004 (768D, FREE)
- **Vector DB**: FAISS IndexFlatL2 (L2 distance search)
- **LLM**: Google Gemini 2.5 Flash (FREE)
- **UI**: Streamlit (3-tab interface)
- **PDF Parser**: PyPDF2
- **Language**: Python 3.14

---

## Process Flow

### Phase 1: Index Building (One-time Setup)

**Step 1: Ingest Documents**
```
PDF/TXT/MD files → Extract text → Clean whitespace
```
- **Code**: `src/app/ingest.py`
- **Methods**: `extract_text_from_pdf()`, `read_text_file()`

**Step 2: Chunk Text**
```
Document text → 300-char chunks (50-char overlap)
```
- **Code**: `src/app/utils.py` → `chunk_text()`
- **Output**: List of chunks with metadata (doc_id, source, chunk_id)

**Step 3: Generate Embeddings**
```
Text chunks → Gemini API → 768D vectors
```
- **Code**: `src/app/embedder.py` → `Embedder.embed_texts()`
- **API**: `genai.embed_content(model="text-embedding-004")`

**Step 4: Build FAISS Index**
```
768D vectors → FAISS IndexFlatL2 → Searchable index
```
- **Code**: `src/app/indexer.py` → `FaissIndexer.add()`
- **Metric**: L2 distance (lower = more similar)

**Step 5: Save to Disk**
```
Save: faiss_index.bin, docs_metadata.pkl, sample_embeddings.pkl
```
- **Code**: `build_index_offline.py`

---

### Phase 2: Query Pre-computation (Optional)

**Step 1: Define Common Queries**
```python
queries = [
    "what is machine learning?",
    "explain supervised learning",
    # ... 5 total queries
]
```

**Step 2: Pre-embed Queries**
```
Queries → Gemini API → 768D vectors → Save to precomputed_queries.pkl
```
- **Code**: `precompute_queries.py`
- **Benefit**: Zero API latency (500ms saved per query)

---

### Phase 3: Runtime Processing

**Step 1: User Input (3 Methods)**

| Tab | Input Method | Embedding |
|-----|--------------|-----------|
| Tab 1 | Custom question | Real-time (500ms) |
| Tab 2 | Pre-computed query | Instant (<1ms) |
| Tab 3 | Upload PDF/TXT/MD | Process on-the-fly |

**Step 2: Query Embedding**
```
User question → Gemini API → 768D query vector
```
- Skipped if pre-computed query selected

**Step 3: Vector Search**
```
Query vector → FAISS L2 search → Top 3 similar chunks
```
- **Time**: ~1ms for 100 vectors
- **Output**: Distances [2.34, 3.67, 4.12] + Indexes [45, 78, 12]

**Step 4: Retrieve Metadata**
```
Indexes → Get chunk text, source, chunk_id from docs_metadata.pkl
```

---

### Phase 4: Answer Generation

**Step 1: Format Sources**
```
For each chunk:
  [Source 1]
  File: filename.pdf
  Chunk ID: DOC_xxx_chunk_45
  Relevance: 2.34
  Content: "Machine learning is..."
```

**Step 2: Build RAG Prompt**
```python
prompt = f"""
**Question:** {user_question}

**Sources:**
{formatted_sources}

**Instructions:**
1. Use sources if relevant, cite as [Source 1]
2. Use general knowledge if sources don't contain answer
3. Provide confidence: [Confidence: High/Medium/Low]
"""
```

**Step 3: Generate Answer**
```
Prompt → Gemini 2.5 Flash → AI Answer
```
- **Config**: `temperature=0.1` (factual), `top_p=0.9`, `max_tokens=512`
- **Time**: ~2 seconds

**Step 4: Display Results**
```
🤖 AI Answer (with citations)
📄 Retrieved Passages (3 sources)
```

---

## Complete Data Flow

```
┌─────────────────────────────────────────────────┐
│              OFFLINE (One-time)                  │
└─────────────────────────────────────────────────┘
Documents → Extract → Chunk → Embed → Index → Save

┌─────────────────────────────────────────────────┐
│              RUNTIME (Per Query)                 │
└─────────────────────────────────────────────────┘
Question → Embed → Search → Retrieve → Format → 
Generate → Display
```

---

## Performance

| Operation | Time | API Calls |
|-----------|------|-----------|
| **Index Building (100 chunks)** | ~51s | 100 |
| **Custom Query** | ~2.5s | 2 (embed + generate) |
| **Pre-computed Query** | ~2s | 1 (generate only) |
| **Upload Document (10 chunks)** | ~7.6s | 12 (10 embed + 1 query + 1 generate) |

---

## Key Features

1. **Hybrid Strategy**: Uses knowledge base when available, general knowledge otherwise
2. **Source Citations**: Every answer cites [Source 1], [Source 2]
3. **Confidence Scoring**: High/Medium/Low based on source quality
4. **3 Input Methods**: Custom, pre-computed, upload
5. **PDF Support**: Upload and query PDFs in real-time
6. **FREE APIs**: Google Gemini (embeddings + LLM)

---

## File Structure

```
├── app_simple.py              # Main UI
├── build_index_offline.py     # Index builder
├── precompute_queries.py      # Query pre-computation
├── src/app/
│   ├── config.py              # Settings
│   ├── embedder.py            # Gemini embeddings
│   ├── generator.py           # LLM wrapper
│   ├── indexer.py             # FAISS wrapper
│   ├── ingest.py              # Document loader
│   └── utils.py               # Text chunking
└── data/
    ├── faiss_index.bin        # Vector index
    ├── docs_metadata.pkl      # Chunk metadata
    └── precomputed_queries.pkl # Pre-embedded queries
```

---

## Design Decisions

| Decision | Reason | Trade-off |
|----------|--------|-----------|
| 300-char chunks, 50 overlap | Simple, consistent | May split sentences |
| FAISS IndexFlatL2 | Exact search (small dataset) | Won't scale to millions |
| Temperature 0.1 | Factual accuracy | Less creative |
| Pre-computed queries | 500ms faster | Limited to 5 queries |
| Hybrid RAG | No "I don't know" responses | May provide unsourced info |

---

## Usage

**Setup:**
```bash
pip install -r requirements.txt
python build_index_offline.py
python precompute_queries.py
```

**Run:**
```bash
streamlit run app_simple.py
```

**Access:** http://localhost:8501

---

*Powered by Google Gemini (FREE) + FAISS + Streamlit*
