# src/app/ingest.py
import os, json
from pathlib import Path
from typing import List, Dict
from .utils import clean_text, chunk_text, make_doc_id
import PyPDF2

def extract_text_from_pdf(path: Path) -> str:
    text = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text.append(page.extract_text() or "")
    return "\n".join(text)

def read_text_file(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def ingest_folder(folder: Path, chunk_size: int, overlap: int) -> List[Dict]:
    docs = []
    for p in folder.iterdir():
        if p.suffix.lower() in [".pdf"]:
            raw = extract_text_from_pdf(p)
        elif p.suffix.lower() in [".txt", ".md"]:
            raw = read_text_file(p)
        else:
            continue
        raw = clean_text(raw)
        doc_id = make_doc_id(prefix=p.stem)
        chunks = chunk_text(raw, chunk_size, overlap)
        for i, chunk in enumerate(chunks):
            docs.append({
                "doc_id": doc_id,
                "source": p.name,
                "chunk_id": f"{doc_id}_chunk_{i}",
                "text": chunk,
                "meta": {"page": i}
            })
    return docs

if __name__ == "__main__":
    from .config import SAMPLE_DOCS, CHUNK_SIZE, CHUNK_OVERLAP
    items = ingest_folder(SAMPLE_DOCS, CHUNK_SIZE, CHUNK_OVERLAP)
    print(f"Ingested {len(items)} chunks.")
