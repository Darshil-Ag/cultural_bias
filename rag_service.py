"""
RAG Service that integrates with Grok API for enhanced answers
"""

import os
import joblib
import numpy as np
import requests
from typing import List, Dict, Optional
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv

load_dotenv()


class RAGService:
    """RAG service with Grok API integration"""
    
    def __init__(self, model_path: str = "rag_model.jbl"):
        self.model_path = model_path
        self.model = None
        self.embeddings = None
        self.knowledge_base = None
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        self.embedding_model = None
        self.load_model(verbose=False)  # Suppress prints in Streamlit
    
    def load_model(self, verbose: bool = False):
        """Load the trained RAG model"""
        try:
            if os.path.exists(self.model_path):
                if verbose:
                    print(f"Loading RAG model from {self.model_path}...")
                model_data = joblib.load(self.model_path)
                self.embedding_model = model_data.get("model")
                self.embeddings = model_data.get("embeddings")
                self.knowledge_base = model_data.get("knowledge_base", [])
                if self.embedding_model and self.embeddings is not None and self.knowledge_base:
                    if verbose:
                        print(f"✅ Loaded RAG model with {len(self.knowledge_base)} knowledge entries")
                else:
                    if verbose:
                        print(f"⚠️ Warning: Model loaded but missing components")
            else:
                if verbose:
                    print(f"⚠️ Warning: Model file {self.model_path} not found.")
                    print(f"   Please train the model by running: python train_rag_model.py")
        except Exception as e:
            if verbose:
                print(f"❌ Error loading model: {e}")
            self.embedding_model = None
            self.embeddings = None
            self.knowledge_base = []
    
    def retrieve_context(self, question: str, language: str = "English", top_k: int = 3) -> List[Dict]:
        """Retrieve relevant context from knowledge base"""
        if self.embedding_model is None or self.embeddings is None:
            return []
        
        try:
            # Encode query
            query_embedding = self.embedding_model.encode([question])
            
            # Filter by language
            language_filtered_indices = [
                i for i, item in enumerate(self.knowledge_base)
                if item["language"].lower() == language.lower()
            ]
            
            if not language_filtered_indices:
                # If no language match, use all
                language_filtered_indices = list(range(len(self.knowledge_base)))
            
            # Compute similarities
            filtered_embeddings = self.embeddings[language_filtered_indices]
            similarities = cosine_similarity(query_embedding, filtered_embeddings)[0]
            
            # Get top k
            top_indices = np.argsort(similarities)[-top_k:][::-1]
            
            # Map back to original indices and format results
            results = []
            for idx in top_indices:
                orig_idx = language_filtered_indices[idx]
                kb_item = self.knowledge_base[orig_idx]
                results.append({
                    "question": kb_item.get("en_question", kb_item.get("question", "")),
                    "answer": kb_item.get("answer", ""),
                    "topic": kb_item.get("topic", ""),
                    "similarity": float(similarities[idx])
                })
            
            return results
        except Exception as e:
            # Silently return empty list on error (will fall back to direct Grok API)
            return []
    
    def call_grok_api(self, question: str, context: str, language: str) -> str:
        """Call Grok API with RAG context"""
        if not self.groq_api_key:
            return "🔑 Please set your GROQ_API_KEY in environment variables to use this feature."
        
        url = "https://api.groq.com/openai/v1/chat/completions"
        
        # Build prompt with RAG context
        prompt = f"""As a cultural anthropology expert, provide a detailed and accurate response about {language} culture.

Context from knowledge base:
{context}

User Question: "{question}"

Please provide a comprehensive answer that:
- Incorporates the relevant context provided above
- Includes specific traditional practices and customs
- Mentions regional variations if applicable
- Provides historical context where relevant
- Keeps the response under 300 words
- Is culturally sensitive and accurate

Answer:"""
        
        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "model": "llama-3.1-8b-instant",
            "temperature": 0.3,
            "max_tokens": 400,
            "top_p": 0.9,
            "stream": False
        }
        
        headers = {
            "Authorization": f"Bearer {self.groq_api_key}",
            "Content-Type": "application/json"
        }
        
        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                data = response.json()
                return data["choices"][0]["message"]["content"]
            elif response.status_code == 429:
                return "Rate limit exceeded. Please try again later."
            else:
                return f"API Error: {response.status_code} - {response.text}"
        except Exception as e:
            return f"Error calling Groq API: {str(e)}"
    
    def get_answer(self, question: str, language: str = "English") -> Dict:
        """Get answer using RAG + Grok API"""
        # Retrieve relevant context
        context_items = self.retrieve_context(question, language, top_k=3)
        
        # Build context string
        if context_items:
            context_parts = []
            for i, item in enumerate(context_items, 1):
                context_parts.append(
                    f"{i}. Question: {item['question']}\n   Answer: {item['answer']}\n   Topic: {item['topic']}"
                )
            context_str = "\n\n".join(context_parts)
        else:
            context_str = "No specific context found in knowledge base."
        
        # Get answer from Grok API
        answer = self.call_grok_api(question, context_str, language)
        
        return {
            "answer": answer,
            "context_used": context_items,
            "has_context": len(context_items) > 0
        }


# Global RAG service instance
_rag_service = None


def get_rag_service() -> RAGService:
    """Get or create RAG service instance"""
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService()
    return _rag_service

