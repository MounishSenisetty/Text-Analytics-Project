# Quick Start Guide

This guide will get you up and running in 5 minutes.

## Step 1: Install Dependencies

```powershell
# Create virtual environment
python -m venv .venv

# Activate it
.venv\Scripts\activate

# Install packages
pip install -r requirements.txt
```

## Step 2: Start the API Server

```powershell
# Set Python path
$env:PYTHONPATH = "src"

# Start server
uvicorn src.app.api:app --reload
```

Server will start at http://localhost:8000

## Step 3: Build the Index

Open a new PowerShell terminal:

```powershell
Invoke-RestMethod -Uri http://localhost:8000/build-index -Method Post
```

This will process the sample documents and create the FAISS index.

## Step 4: Query the System

```powershell
$body = @{
    query = "What is machine learning?"
    top_k = 5
} | ConvertTo-Json

Invoke-RestMethod -Uri http://localhost:8000/query -Method Post -Body $body -ContentType "application/json"
```

## Step 5: Try the UI (Optional)

In a new terminal:

```powershell
$env:PYTHONPATH = "src"
streamlit run src/app/ui_streamlit.py
```

Open http://localhost:8501 in your browser.

## Adding OpenAI Support

To use OpenAI for answer generation:

```powershell
$env:OPENAI_API_KEY = "your-api-key-here"
$env:LLM_PROVIDER = "openai"
```

Then restart the server.

## Next Steps

- Add your own documents to `data/sample_docs/`
- Rebuild the index with `/build-index`
- Check `README.md` for full documentation
- Run tests with `pytest tests/`
