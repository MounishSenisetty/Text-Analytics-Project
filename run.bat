@echo off
REM run.bat - Run the RAG Streamlit Application (Windows)

echo ==========================================
echo   Topic-Aware RAG System with Gemini AI  
echo ==========================================
echo.

REM Activate virtual environment if it exists
if exist ".venv\Scripts\activate.bat" (
    echo Activating virtual environment...
    call .venv\Scripts\activate.bat
) else if exist "venv\Scripts\activate.bat" (
    echo Activating virtual environment...
    call venv\Scripts\activate.bat
)

REM Check if required data files exist
if not exist "data\faiss_index.bin" (
    echo WARNING: Index not found. Building index first...
    python build_index_offline.py
)

if not exist "data\precomputed_queries.pkl" (
    echo WARNING: Pre-computed queries not found. Creating demo index...
    python create_demo_index.py
)

REM Check if .env exists
if not exist ".env" (
    echo WARNING: .env file not found. Please create it with your GEMINI_API_KEY
    echo.
)

echo.
echo Starting Streamlit application...
echo The app will open at http://localhost:8501
echo.

REM Run the Streamlit app
streamlit run app_simple.py
