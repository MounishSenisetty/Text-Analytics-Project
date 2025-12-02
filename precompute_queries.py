"""
Pre-compute embeddings for common queries to avoid loading model at runtime.
"""
import sys
sys.path.insert(0, 'src')

from app.embedder import Embedder
import pickle

print("🔍 Pre-computing query embeddings...")

# Define common queries
queries = [
    "what is machine learning?",
    "explain supervised learning",
    "what is deep learning?",
    "tell me about neural networks",
    "what are the types of machine learning?"
]

# Create embeddings
embedder = Embedder()
print(f"   Embedding {len(queries)} queries...")

embeddings_dict = {}
for query in queries:
    print(f"   - {query}")
    embedding = embedder.embed_texts([query])[0]
    embeddings_dict[query] = embedding

# Save to disk
with open('data/precomputed_queries.pkl', 'wb') as f:
    pickle.dump(embeddings_dict, f)

print(f"\n✅ Saved {len(queries)} pre-computed query embeddings")
print("   File: data/precomputed_queries.pkl")
print(f"   Dimension: {len(list(embeddings_dict.values())[0])}")
print("\n🚀 Now run: streamlit run app_simple.py")
