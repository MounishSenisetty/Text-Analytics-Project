# src/app/embedder.py
from typing import List
import numpy as np
import os
from .config import GEMINI_API_KEY

class Embedder:
    def __init__(self, model_name="models/text-embedding-004"):
        # Lazy loading - only load Google AI client when needed
        self.model_name = model_name
        self.client_initialized = False
        self.dim = 768  # text-embedding-004 dimension

    def _init_client(self):
        if not self.client_initialized:
            import google.generativeai as genai
            genai.configure(api_key=GEMINI_API_KEY)
            self.client_initialized = True

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        self._init_client()
        import google.generativeai as genai
        import time
        
        # Google has batch limit, process individually with retry logic
        all_embeddings = []
        
        for i, text in enumerate(texts):
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    result = genai.embed_content(
                        model=self.model_name,
                        content=text,
                        task_type="retrieval_document"
                    )
                    all_embeddings.append(result['embedding'])
                    
                    # Small delay to avoid rate limits (every 5 requests)
                    if (i + 1) % 5 == 0:
                        time.sleep(1)
                    break
                    
                except Exception as e:
                    if attempt < max_retries - 1:
                        # Wait before retry (exponential backoff)
                        wait_time = (2 ** attempt)
                        time.sleep(wait_time)
                    else:
                        raise Exception(f"Failed to embed text after {max_retries} attempts: {str(e)}")
        
        return all_embeddings

# FREE Google Gemini embeddings - no API costs!
