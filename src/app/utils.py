# src/app/utils.py
import re, uuid
from typing import Dict

def clean_text(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s

def make_doc_id(prefix="DOC") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"

def chunk_text(text: str, chunk_size: int, overlap: int):
    """
    Split text into overlapping chunks by characters.
    chunk_size: number of characters per chunk
    overlap: number of overlapping characters between chunks
    """
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]
        
        # Only add non-empty chunks
        if chunk.strip():
            chunks.append(chunk.strip())
        
        # Move forward, accounting for overlap
        start += chunk_size - overlap
        
        # Prevent infinite loop
        if chunk_size <= overlap:
            break
    
    return chunks if chunks else [text]  # Return original if no chunks created
