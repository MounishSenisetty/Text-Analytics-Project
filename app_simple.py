# Simple RAG Demo App - Working Version
import streamlit as st
import os
os.environ["GEMINI_API_KEY"] = "AIzaSyDF5orPThRtPTzMQyTDAcAfu1OdR4KQgLA"

import sys
sys.path.insert(0, 'src')

from app.indexer import FaissIndexer
import pickle
import numpy as np

# Page config
st.set_page_config(page_title="RAG System", page_icon="🔍", layout="wide")

st.title("🔍 RAG System")
st.markdown("**Semantic search with AI answer generation**")

# Load data
@st.cache_resource
def load_data():
    with open('data/docs_metadata.pkl', 'rb') as f:
        docs = pickle.load(f)
    
    with open('data/sample_embeddings.pkl', 'rb') as f:
        emb_data = pickle.load(f)
    
    indexer = FaissIndexer(dim=emb_data['dim'])
    indexer.load('data/faiss_index.bin')
    
    with open('data/precomputed_queries.pkl', 'rb') as f:
        precomputed = pickle.load(f)
    
    return docs, indexer, precomputed

try:
    docs, indexer, precomputed_queries = load_data()
    st.sidebar.success(f"✅ {len(docs)} chunks indexed")
except Exception as e:
    st.error(f"❌ Error loading data: {e}")
    st.stop()

# Sidebar
st.sidebar.metric("Pre-computed Queries", len(precomputed_queries))
st.sidebar.divider()
top_k = st.sidebar.slider("Top K Results", 1, 5, 3)
show_scores = st.sidebar.checkbox("Show Scores", value=True)
st.sidebar.divider()
use_llm = st.sidebar.checkbox("Enable Gemini AI", value=True)

# Main UI - Tabs for different input methods
tab1, tab2, tab3 = st.tabs(["📝 Type Question", "🔘 Quick Select", "📄 Upload Document"])

# Tab 1: Custom Question Input
with tab1:
    st.subheader("Ask Your Own Question")
    custom_query = st.text_input("Enter your question:", placeholder="What is machine learning?", key="custom_q")
    search_custom = st.button("🔍 Search", key="btn_custom", type="primary")
    selected = custom_query if search_custom and custom_query else None
    query_embedding = None

# Tab 2: Pre-computed Queries
with tab2:
    st.subheader("Select a Pre-computed Query")
    queries = list(precomputed_queries.keys())
    cols = st.columns(2)
    for i, q in enumerate(queries):
        if cols[i % 2].button(f"🔍 {q.title()}", key=f"q_{i}", use_container_width=True):
            selected = q
            query_embedding = precomputed_queries[q]

# Tab 3: Document Upload
with tab3:
    st.subheader("Upload Your Document")
    uploaded_file = st.file_uploader("Upload a document", type=['txt', 'md', 'pdf'], key="upload")
    upload_query = st.text_input("Ask a question about this document:", placeholder="Summarize this document", key="upload_q")
    search_upload = st.button("🔍 Search in Document", key="btn_upload", type="primary")
    
    if uploaded_file and search_upload and upload_query:
        # Process uploaded document
        if uploaded_file.type == "application/pdf":
            # Extract text from PDF
            import PyPDF2
            import io
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(uploaded_file.read()))
            file_text = ""
            for page in pdf_reader.pages:
                file_text += page.extract_text() or ""
            st.success(f"✅ Uploaded PDF: {uploaded_file.name} ({len(pdf_reader.pages)} pages, {len(file_text)} characters)")
        else:
            # Read text file
            file_text = uploaded_file.read().decode('utf-8')
            st.success(f"✅ Uploaded: {uploaded_file.name} ({len(file_text)} characters)")
        
        # Chunk the uploaded text
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
        from app.utils import chunk_text
        chunks = chunk_text(file_text, chunk_size=300, overlap=50)
        st.info(f"📚 Created {len(chunks)} chunks")
        
        # Embed chunks using Gemini with fallback
        try:
            # Limit chunks to avoid rate limits
            max_chunks = 10
            if len(chunks) > max_chunks:
                st.warning(f"⚠️ Document has {len(chunks)} chunks. Processing first {max_chunks} to avoid rate limits.")
                chunks = chunks[:max_chunks]
            
            # Try Gemini API first
            use_fallback = False
            try:
                from app.embedder import Embedder
                embedder = Embedder()
                
                with st.spinner(f"Embedding {len(chunks)} document chunks using Gemini API..."):
                    chunk_embeddings = embedder.embed_texts(chunks)
                
                with st.spinner("Embedding your question..."):
                    query_vec = embedder.embed_texts([upload_query])[0]
                    
            except Exception as api_error:
                st.warning(f"⚠️ API Error: {str(api_error)[:100]}... Using fallback embeddings.")
                use_fallback = True
            
            # Fallback to simple hash-based embeddings
            if use_fallback:
                def simple_embed(text):
                    import hashlib
                    vec = [0.0] * 384
                    for i, char in enumerate(text.lower()[:384]):
                        vec[i % 384] += ord(char) / 1000.0
                    # Add some text statistics
                    vec[0] = len(text) / 1000.0
                    vec[1] = text.count(' ') / 100.0
                    return vec
                
                chunk_embeddings = [simple_embed(c) for c in chunks]
                query_vec = simple_embed(upload_query)
            
            # Create temporary index
            temp_indexer = FaissIndexer(dim=len(chunk_embeddings[0]))
            temp_indexer.add(chunk_embeddings)
            
            # Search in uploaded document
            distances, indexes = temp_indexer.search(query_vec, top_k=min(top_k, len(chunks)))
            
            # Create temporary docs structure
            temp_docs = []
            for i, chunk in enumerate(chunks):
                temp_docs.append({
                    'text': chunk,
                    'source': uploaded_file.name,
                    'chunk_id': f'chunk_{i}'
                })
            
            # Prepare hits
            hits = []
            for dist, idx in zip(distances, indexes):
                hit = temp_docs[idx].copy()
                hit['score'] = float(dist)
                hits.append(hit)
            
            # Generate answer for uploaded doc
            if use_llm:
                with st.expander("🤖 AI Answer", expanded=True):
                    try:
                        import google.generativeai as genai
                        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
                        
                        # RAG prompt for uploaded document with enhanced formatting
                        sources_formatted = ""
                        for i, h in enumerate(hits, 1):
                            sources_formatted += f"\n[Excerpt {i}]\nFile: {h['source']}\nRelevance: {h.get('score', 'N/A')}\nContent:\n{h['text']}\n---\n"
                        
                        prompt = f"""You are an expert AI assistant for a RAG (Retrieval-Augmented Generation) system.

**ANSWER STRATEGY:**
1. **First**, check if the uploaded document excerpts below contain relevant information
2. **If excerpts are relevant**: Answer using the excerpts and cite them inline: [Excerpt 1] or [Excerpt 2]
3. **If excerpts are NOT relevant**: Answer using your general knowledge and state: "[Note: Answer from general knowledge as the document doesn't contain this specific information]"

**ANSWER QUALITY:**
- Be concise (2-3 sentences unless more detail needed)
- Use bullet points for multiple items
- Provide confidence level at end: [Confidence: High/Medium/Low]

**Question:**
{upload_query}

**Document Excerpts:**
{sources_formatted}

**Your Answer:**"""
                        
                        with st.spinner("Generating..."):
                            # Advanced config for factual accuracy
                            generation_config = {
                                "temperature": 0.1,
                                "top_p": 0.9,
                                "max_output_tokens": 512,
                            }
                            model = genai.GenerativeModel("gemini-2.5-flash", generation_config=generation_config)
                            response = model.generate_content(prompt)
                            st.markdown(response.text)
                    except Exception as e:
                        st.error(f"AI Error: {str(e)}")
            
            # Show passages from uploaded doc
            st.subheader("📄 Retrieved Passages")
            for i, hit in enumerate(hits, 1):
                with st.expander(f"**{i}. {hit['source']}**", expanded=(i==1)):
                    if show_scores:
                        st.caption(f"Score: {hit['score']:.4f}")
                    st.write(hit['text'])
            
            st.stop()  # Don't process further
            
        except Exception as e:
            st.error(f"Error processing upload: {str(e)}")
            st.exception(e)

# Search and display (for Tab 1 & Tab 2)
if selected:
    st.divider()
    st.subheader(f"Results: *{selected.title() if len(selected) < 100 else selected[:100]+'...'}*")
    
    try:
        # Get query embedding
        if query_embedding is None:
            # Embed custom query using Gemini
            from app.embedder import Embedder
            embedder = Embedder()
            with st.spinner("Embedding your question..."):
                qvec = embedder.embed_texts([selected])[0]
        else:
            # Use pre-computed embedding
            qvec = query_embedding
        
        # Search
        distances, indexes = indexer.search(qvec, top_k=top_k)
        
        hits = []
        for dist, idx in zip(distances, indexes):
            hit = docs[idx].copy()
            hit['score'] = float(dist)
            hits.append(hit)
        
        # Generate AI answer
        if use_llm:
            with st.expander("🤖 AI Answer", expanded=True):
                try:
                    import google.generativeai as genai
                    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
                    
                    # Build enhanced RAG prompt with structured sources
                    sources_formatted = ""
                    for i, h in enumerate(hits, 1):
                        sources_formatted += f"\n[Source {i}]\nFile: {h['source']}\nChunk ID: {h.get('chunk_id', 'N/A')}\nRelevance Score: {h.get('score', 'N/A')}\nContent:\n{h['text']}\n---\n"
                    
                    prompt = f"""You are an expert AI assistant for a RAG (Retrieval-Augmented Generation) system.

**ANSWER STRATEGY:**
1. **First**, check if the provided sources below contain relevant information for the question
2. **If sources are relevant**: Answer using ONLY the information from sources and cite them inline: [Source 1] or [Source 2]
3. **If sources are NOT relevant**: Answer using your general knowledge and clearly state: "[Note: Answer from general knowledge as the knowledge base doesn't contain this information]"

**ANSWER QUALITY GUIDELINES:**
- Be concise and direct (2-3 sentences maximum unless more detail needed)
- Use clear, professional language
- Use bullet points or numbered lists for multi-part answers
- Provide confidence level at end: [Confidence: High/Medium/Low]
  - High: Information directly from sources OR well-established general knowledge
  - Medium: Partial information from sources OR less certain general knowledge
  - Low: Limited information available

**Question:**
{selected}

**Sources from Knowledge Base:**
{sources_formatted}

**Your Answer:**"""
                    
                    with st.spinner("Generating..."):
                        # Advanced config for factual accuracy
                        generation_config = {
                            "temperature": 0.1,
                            "top_p": 0.9,
                            "max_output_tokens": 512,
                        }
                        model = genai.GenerativeModel("gemini-2.5-flash", generation_config=generation_config)
                        response = model.generate_content(prompt)
                        st.markdown(response.text)
                except Exception as e:
                    st.error(f"AI Error: {str(e)}")
        
        # Show passages
        st.subheader("📄 Retrieved Passages")
        for i, hit in enumerate(hits, 1):
            with st.expander(f"**{i}. {hit['source']}**", expanded=(i==1)):
                if show_scores:
                    st.caption(f"Score: {hit['score']:.4f}")
                st.write(hit['text'])
    
    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.exception(e)
else:
    st.info("👆 Click a query button above")

st.divider()
st.caption("📚 Powered by FAISS + Gemini 2.5 Flash")
