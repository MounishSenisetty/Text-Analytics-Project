"""
Build the index offline and save it to disk.
Run this ONCE, then use the lightweight UI.
"""
import sys
sys.path.insert(0, 'src')

from app.ingest import ingest_folder
from app.embedder import Embedder
from app.indexer import FaissIndexer
from app.config import SAMPLE_DOCS, CHUNK_SIZE, CHUNK_OVERLAP
import pickle

print("🔨 Building index offline...")

# Step 1: Ingest documents
print("📚 Ingesting documents...")
docs = ingest_folder(SAMPLE_DOCS, CHUNK_SIZE, CHUNK_OVERLAP)
print(f"   Found {len(docs)} chunks")

# Step 2: Create embeddings
print("🧮 Creating embeddings (this may take a moment)...")
embedder = Embedder()
texts = [d["text"] for d in docs]
vectors = embedder.embed_texts(texts)
print(f"   Created {len(vectors)} embeddings of dimension {len(vectors[0])}")

# Step 3: Build FAISS index
print("📊 Building FAISS index...")
indexer = FaissIndexer(dim=len(vectors[0]))
indexer.add(vectors)

# Step 4: Save to disk
print("💾 Saving to disk...")
with open('data/docs_metadata.pkl', 'wb') as f:
    pickle.dump(docs, f)

indexer.save('data/faiss_index.bin')

# Save embeddings for query-time use
with open('data/sample_embeddings.pkl', 'wb') as f:
    pickle.dump({'vectors': vectors, 'dim': len(vectors[0])}, f)

print("✅ Index built successfully!")
print("\n📁 Files created:")
print("   - data/docs_metadata.pkl (document metadata)")
print("   - data/faiss_index.bin (FAISS index)")
print("   - data/sample_embeddings.pkl (sample embeddings)")
print("\n🚀 Now run: streamlit run app_ui_light.py")
