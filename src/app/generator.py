# src/app/generator.py
from typing import List, Dict
import os
from .config import LLM_PROVIDER, OPENAI_API_KEY, OPENAI_MODEL

try:
    import openai
except ImportError:
    openai = None

try:
    import google.generativeai as genai
except ImportError:
    genai = None

PROMPT_TEMPLATE = """You are an expert AI assistant for a Retrieval-Augmented Generation (RAG) system.

**ANSWER STRATEGY:**
1. **First**, check if the provided sources below contain relevant information for the question
2. **If sources are relevant**: Answer using ONLY the information from sources and cite them inline using [Source X]
3. **If sources are NOT relevant or empty**: Answer using your general knowledge, but clearly state: "[Note: This answer is from general knowledge as the knowledge base doesn't contain this information]"

**ANSWER QUALITY GUIDELINES:**
- Be concise and direct (2-3 sentences maximum unless more detail is needed)
- Use clear, professional language
- Structure multi-part answers with bullet points or numbered lists
- Maintain context from the question in your response

**CONFIDENCE SCORING:**
- Provide a confidence level at the end: [Confidence: High/Medium/Low]
- High: Information directly from sources OR well-established general knowledge
- Medium: Partial information from sources OR less certain general knowledge
- Low: Limited information available

**Question:**
{query}

**Sources from Knowledge Base:**
{sources}

**Your Answer:**
"""

class Generator:
    def __init__(self):
        self.gemini_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        
        if LLM_PROVIDER == "openai" and OPENAI_API_KEY and openai:
            openai.api_key = OPENAI_API_KEY
        elif LLM_PROVIDER == "gemini" and self.gemini_api_key and genai:
            genai.configure(api_key=self.gemini_api_key)
        elif self.gemini_api_key and genai:  # Auto-detect Gemini if key is present
            genai.configure(api_key=self.gemini_api_key)

    def _build_prompt(self, query: str, hits: List[Dict]) -> str:
        """Build enhanced prompt with structured source formatting"""
        sources_text = ""
        for i, h in enumerate(hits, 1):
            sources_text += f"""
[Source {i}]
File: {h['source']}
Chunk ID: {h['chunk_id']}
Relevance Score: {h.get('score', 'N/A')}
Content:
{h['text']}
---"""
        return PROMPT_TEMPLATE.format(query=query, sources=sources_text)

    def generate_openai(self, prompt: str, model=OPENAI_MODEL):
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[{"role":"system","content":"You are a helpful assistant."},
                      {"role":"user","content":prompt}],
            temperature=0.0,
            max_tokens=512
        )
        return resp.choices[0].message.content
    
    def generate_gemini(self, prompt: str, model="gemini-2.5-flash"):
        """Generate answer using Google Gemini API with advanced configuration"""
        try:
            # Advanced generation config for better RAG responses
            generation_config = {
                "temperature": 0.1,  # Low temperature for factual accuracy
                "top_p": 0.9,
                "top_k": 40,
                "max_output_tokens": 512,
            }
            
            # Safety settings to allow educational content
            safety_settings = [
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
            ]
            
            model_obj = genai.GenerativeModel(
                model,
                generation_config=generation_config,
                safety_settings=safety_settings
            )
            
            response = model_obj.generate_content(prompt)
            return response.text
            
        except Exception as e:
            return f"Gemini API Error: {str(e)}"

    def generate(self, query: str, hits: List[Dict]):
        prompt = self._build_prompt(query, hits)
        
        # Try Gemini first if API key is available
        if self.gemini_api_key and genai:
            try:
                return self.generate_gemini(prompt)
            except Exception as e:
                pass  # Fall through to OpenAI or fallback
        
        # Try OpenAI
        if LLM_PROVIDER == "openai" and OPENAI_API_KEY and openai:
            try:
                return self.generate_openai(prompt)
            except Exception as e:
                pass
        
        # Fallback
        return "LLM not configured. Set GEMINI_API_KEY or OPENAI_API_KEY environment variable.\n\nHere are the retrieved passages:\n" + "\n\n".join([f"[{h['source']}]\n{h['text'][:200]}..." for h in hits])
