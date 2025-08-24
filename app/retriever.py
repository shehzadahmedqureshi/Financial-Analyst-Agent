from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import settings
from .embeddings import get_embeddings_retriever
from .schemas import Chunk


def _read_text_from_file(path: Path) -> Optional[str]:
    try:
        if path.suffix.lower() in {".txt"}:
            return path.read_text(encoding="utf-8", errors="ignore")
        if path.suffix.lower() in {".json"}:
            data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
            return json.dumps(data, ensure_ascii=False)
        if path.suffix.lower() in {".jsonl", ".ndjson"}:
            lines = []
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    lines.append(json.dumps(obj, ensure_ascii=False))
                except Exception:
                    lines.append(line)
            return "\n".join(lines)
        if path.suffix.lower() in {".csv"}:
            # Light-weight CSV to text: header + rows as pipe-joined
            import csv

            with path.open("r", encoding="utf-8", errors="ignore") as f:
                reader = csv.reader(f)
                rows = list(reader)
            if not rows:
                return None
            header = rows[0]
            texts = [" | ".join(header)]
            for row in rows[1:]:
                texts.append(" | ".join(row))
            return "\n".join(texts)
    except Exception:
        return None
    return None


def _simple_sentences(text: str) -> List[str]:
    # Basic sentence segmentation that respects newlines and punctuation.
    text = re.sub(r"\s+", " ", text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    # Split long sentences by commas to help chunking
    result: List[str] = []
    for s in sentences:
        if len(s) > 600:
            parts = re.split(r",\s+", s)
            result.extend(parts)
        else:
            result.append(s)
    return [s.strip() for s in result if s.strip()]


def _chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    sentences = _simple_sentences(text)
    chunks: List[str] = []
    buffer: List[str] = []
    current_len = 0
    for sent in sentences:
        if current_len + len(sent) + 1 > chunk_size and buffer:
            chunk = " ".join(buffer).strip()
            if chunk:
                chunks.append(chunk)
            # Start new buffer with overlap from previous
            if overlap > 0 and chunks:
                tail = chunks[-1][-overlap:]
                buffer = [tail, sent]
                current_len = len(tail) + len(sent)
            else:
                buffer = [sent]
                current_len = len(sent)
        else:
            buffer.append(sent)
            current_len += len(sent) + 1
    if buffer:
        chunk = " ".join(buffer).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def _paths_for_domain(domain: str) -> Tuple[Path, Path, Path]:
    if domain == "web":
        base = settings.index_root
        return (
            settings.data_root / "web",
            base / "tfidf_index_web.pkl",
            base / "tfidf_chunks_web.jsonl",
        )
    # default internal
    base = settings.index_root
    return (
        settings.data_root / "internal",
        base / "tfidf_index_internal.pkl",
        base / "tfidf_chunks_internal.jsonl",
    )


def build_or_load_index(force_rebuild: bool = False, domain: str = "internal") -> Tuple[TfidfVectorizer, any, List[Chunk]]:
    data_root, index_path, meta_path = _paths_for_domain(domain)
    if index_path.exists() and meta_path.exists() and not force_rebuild:
        vectorizer, matrix = joblib.load(index_path)
        chunks: List[Chunk] = []
        with meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                chunks.append(Chunk(**obj))
        return vectorizer, matrix, chunks

    # Build index
    files = [p for p in data_root.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".json", ".jsonl", ".ndjson", ".csv"}]
    chunks: List[Chunk] = []
    for file_path in files:
        text = _read_text_from_file(file_path)
        if not text:
            continue
        source_id = str(file_path.relative_to(settings.data_root))
        for idx, chunk_text in enumerate(_chunk_text(text)):
            chunks.append(Chunk(source_id=source_id, path=str(file_path), chunk_index=idx, text=chunk_text))

    corpus = [c.text for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_df=0.9)
    matrix = vectorizer.fit_transform(corpus)

    # Persist
    joblib.dump((vectorizer, matrix), index_path)
    with meta_path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.__dict__, ensure_ascii=False) + "\n")

    return vectorizer, matrix, chunks


def retrieve(query: str, k: int = 8, domain: str = "internal") -> List[Dict]:
    # Get TF-IDF results
    vectorizer, matrix, chunks = build_or_load_index(domain=domain)
    qv = vectorizer.transform([query])
    tfidf_sims = cosine_similarity(qv, matrix)[0]
    
    # Get embeddings results if available
    embeddings_retriever = get_embeddings_retriever()
    if embeddings_retriever:
        try:
            # Build embeddings index if needed
            embeddings_retriever.build_embeddings_index(chunks)
            
            # Get query embedding and similarity
            query_embedding = embeddings_retriever.get_query_embedding(query)
            semantic_results = embeddings_retriever.similarity_search(query_embedding, k=k*2)  # Get more results for better hybrid scoring
            
            # Hybrid scoring: combine TF-IDF and semantic scores
            results = []
            for i, chunk in enumerate(chunks):
                tfidf_score = float(tfidf_sims[i])
                semantic_score = 0.0
                
                # Find semantic score if available
                chunk_id = f"{chunk.source_id}_{chunk.chunk_index}"
                for sem_result in semantic_results:
                    if sem_result["id"] == chunk_id:
                        semantic_score = sem_result["score"]
                        break
                
                # Enhanced hybrid score based on question type
                if any(word in query.lower() for word in ["competitor", "competition", "rival"]):
                    # For competitor questions, prioritize semantic similarity
                    hybrid_score = 0.8 * semantic_score + 0.2 * tfidf_score
                elif any(word in query.lower() for word in ["revenue", "financial", "earnings"]):
                    # For financial questions, balance both approaches
                    hybrid_score = 0.6 * semantic_score + 0.4 * tfidf_score
                else:
                    # Default hybrid score
                    hybrid_score = 0.7 * semantic_score + 0.3 * tfidf_score
                
                # Boost score for chunks that contain relevant keywords
                keyword_boost = 0.0
                query_words = query.lower().split()
                chunk_text_lower = chunk.text.lower()
                
                for word in query_words:
                    if len(word) > 3 and word in chunk_text_lower:
                        keyword_boost += 0.1
                
                hybrid_score += min(keyword_boost, 0.3)  # Cap boost at 0.3
                
                results.append({
                    "text": chunk.text,
                    "score": hybrid_score,
                    "tfidf_score": tfidf_score,
                    "semantic_score": semantic_score,
                    "source_id": chunk.source_id,
                    "path": chunk.path,
                    "chunk_index": chunk.chunk_index,
                    "char_start": 0,
                    "char_end": min(len(chunk.text), 400),
                    "source_type": "web" if domain == "web" else "local",
                })
            
            # Sort by hybrid score and filter out very low quality results
            results.sort(key=lambda x: x["score"], reverse=True)
            filtered_results = [r for r in results if r["score"] > 0.1]  # Filter out very low scores
            
            return filtered_results[:k]
            
        except Exception as e:
            print(f"Embeddings failed, falling back to TF-IDF: {e}")
    
    # Fallback to TF-IDF only with keyword boosting
    results = []
    for idx, score in enumerate(tfidf_sims):
        if score > 0.01:  # Filter out very low TF-IDF scores
            c = chunks[idx]
            
            # Apply keyword boosting
            boosted_score = float(score)
            query_words = query.lower().split()
            chunk_text_lower = c.text.lower()
            
            for word in query_words:
                if len(word) > 3 and word in chunk_text_lower:
                    boosted_score += 0.1
            
            start = 0
            end = min(len(c.text), 400)
            results.append({
                "text": c.text,
                "score": boosted_score,
                "tfidf_score": float(score),
                "semantic_score": 0.0,
                "source_id": c.source_id,
                "path": c.path,
                "chunk_index": c.chunk_index,
                "char_start": start,
                "char_end": end,
                "source_type": "web" if domain == "web" else "local",
            })
    
    # Sort by boosted score and return top k
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:k]
