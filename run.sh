#!/usr/bin/env bash
# run.sh - Run the RAG Streamlit Application

echo "=========================================="
echo "  Topic-Aware RAG System with Gemini AI  "
echo "=========================================="
echo ""

# Activate virtual environment if it exists
if [ -d ".venv" ]; then
    echo "Activating virtual environment..."
    source .venv/bin/activate
elif [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
fi

# Check if required data files exist
if [ ! -f "data/faiss_index.bin" ]; then
    echo "⚠️  Index not found. Building index first..."
    python build_index_offline.py
fi

if [ ! -f "data/precomputed_queries.pkl" ]; then
    echo "⚠️  Pre-computed queries not found. Creating demo index..."
    python create_demo_index.py
fi

# Check if .env exists
if [ ! -f ".env" ]; then
    echo "⚠️  Warning: .env file not found. Please create it with your GEMINI_API_KEY"
    echo ""
fi

echo ""
echo "🚀 Starting Streamlit application..."
echo "📍 The app will open at http://localhost:8501"
echo ""

# Run the Streamlit app
streamlit run app_simple.py
