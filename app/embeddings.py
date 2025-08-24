from __future__ import annotations

import os

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
import groq
import chromadb
from tenacity import retry, stop_after_attempt, wait_exponential

from .config import settings
from .schemas import Chunk


class GroqEmbedder:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        key = api_key or os.getenv("GROQ_API_KEY") or settings.groq_api_key
        if not key:
            raise ValueError("GROQ_API_KEY environment variable is required")
        self.client = groq.Groq(api_key=key)
        self.model = model or settings.groq_model
        
        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(path=str(settings.storage_root / "chromadb"))
        self.collection_name = "chunks"
        self._ensure_collection()

    def _ensure_collection(self):
        """Ensure ChromaDB collection exists"""
        try:
            self.collection = self.chroma_client.get_collection(self.collection_name)
        except:
            self.collection = self.chroma_client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def embed_text(self, text: str) -> List[float]:
        """Get embeddings for a single text using Groq API"""
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Error getting embeddings: {e}")
            raise

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for multiple texts using Groq API"""
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=texts
            )
            return [data.embedding for data in response.data]
        except Exception as e:
            print(f"Error getting batch embeddings: {e}")
            raise

    def build_embeddings_index(self, chunks: List[Chunk], force_rebuild: bool = False) -> None:
        """Build embeddings index in ChromaDB"""
        if not force_rebuild and self.collection.count() > 0:
            print("Embeddings index already exists, skipping rebuild")
            return
        
        print("Building embeddings index in ChromaDB...")
        
        # Clear existing collection if rebuilding
        if force_rebuild:
            self.chroma_client.delete_collection(self.collection_name)
            self._ensure_collection()
        
        # Get embeddings for all chunks
        texts = [chunk.text for chunk in chunks]
        embeddings = self.embed_batch(texts)
        
        # Prepare metadata and IDs
        metadatas = []
        ids = []
        for chunk in chunks:
            metadatas.append({
                "source_id": chunk.source_id,
                "path": chunk.path,
                "chunk_index": chunk.chunk_index,
                "text_length": len(chunk.text)
            })
            ids.append(f"{chunk.source_id}_{chunk.chunk_index}")
        
        # Add to ChromaDB
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"Added {len(chunks)} chunks to ChromaDB index")

    def get_query_embedding(self, query: str) -> List[float]:
        """Get embedding for a query"""
        return self.embed_text(query)

    def similarity_search(self, query_embedding: List[float], k: int = 8) -> List[Dict[str, Any]]:
        """Find most similar chunks using ChromaDB"""
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                include=["documents", "metadatas", "distances"]
            )
            
            # Format results
            formatted_results = []
            for i in range(len(results["ids"][0])):
                formatted_results.append({
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                    "score": 1.0 - results["distances"][0][i],  # Convert distance to similarity score
                    "id": results["ids"][0][i]
                })
            
            return formatted_results
            
        except Exception as e:
            print(f"ChromaDB search failed: {e}")
            return []


# app/embeddings.py

def get_embeddings_retriever() -> Optional[GroqEmbedder]:
    # If env var is explicitly present but empty → treat as disabled
    if "GROQ_API_KEY" in os.environ:
        env_val = os.environ.get("GROQ_API_KEY") or ""
        if not env_val.strip():
            return None
        key = env_val
    else:
        key = settings.groq_api_key or ""

    if not settings.use_hybrid_retrieval or not key:
        return None
    try:
        return GroqEmbedder(api_key=key)
    except Exception as e:
        print(f"Failed to initialize embeddings: {e}")
        return None
