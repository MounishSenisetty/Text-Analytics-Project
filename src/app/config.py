# src/app/config.py
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / '.env')

DATA_DIR = ROOT / "data"
SAMPLE_DOCS = DATA_DIR / "sample_docs"
EMBED_DIR = ROOT / "data" / "embeddings"
EMBED_DIR.mkdir(parents=True, exist_ok=True)

# Embedding/model options
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "models/text-embedding-004")  # Google Gemini embedding model (FREE)
CROSS_ENCODER_MODEL = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# Google Gemini API (for embeddings + LLM)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")  # options: "gemini"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")  # LLM for generation

# FAISS files
FAISS_INDEX_PATH = EMBED_DIR / "faiss.index"
METADATA_DB = ROOT / "src" / "app" / "metadata.db"

# chunking config
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 512))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 64))

# retrieval params
TOP_K = int(os.getenv("TOP_K", 10))
RERANK_K = int(os.getenv("RERANK_K", 5))
