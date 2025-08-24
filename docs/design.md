### Design Note (Mini Analyst Agent)

#### Graph Design

The agent is a linear LangGraph pipeline:

1. `doc_retriever`: retrieves top-k chunks from internal corpus (web on demand)
2. `structured_extractor`: heuristic extraction of structured facts with `source_refs`
3. `validator`: deduplicates and performs simple consistency checks
4. `web_fetch`: conditional retrieval from `data/web` if question implies web context
5. `compose_answer`: composes answer text from high-ranked snippets

State persists per node in SQLite via `runs.state_json` and final `answers.payload_json` for resumability.

#### Chunking Strategy

Lightweight sentence-based splitter with overlap: chunk size ~800 chars, overlap ~120 chars. CSVs are transformed to textual lines `header | row` to remain searchable.

#### Hybrid Retrieval Architecture

**Why Hybrid Approach?**

- **TF-IDF**: Captures exact keyword matches, handles structured data well
- **Semantic Embeddings**: Understands context, synonyms, and semantic relationships
- **Combined**: Best of both worlds - precise matching + semantic understanding

**Why ChromaDB?**

- **Vector Database**: Proper storage and indexing of high-dimensional embeddings
- **Fast Similarity Search**: Approximate Nearest Neighbor (ANN) algorithms for scalability
- **Metadata Storage**: Rich chunk metadata (source, path, index) alongside vectors
- **Persistence**: Survives restarts, no need to rebuild embeddings

**Why Mixtral-8x7b-32768?**

- **Context Window**: 32,768 tokens - can process entire documents in one pass
- **Financial Understanding**: Trained on business/financial language, good at metrics
- **Multilingual**: Handles EU market data and international content
- **Groq API**: Fast inference (~100ms), generous free tier (500 req/min)
- **Quality**: Higher quality embeddings than smaller models, better semantic understanding

**Implementation Details:**

- **Embedding Storage**: ChromaDB with cosine similarity space
- **Hybrid Scoring**: `final_score = 0.7 * semantic_score + 0.3 * tfidf_score`
- **Fallback**: TF-IDF only if embeddings fail
- **Retry Logic**: Exponential backoff for API failures

#### Grounding and Citations

Every extracted fact carries `source_refs` including `path`, `chunk_index`, and character bounds. Tests assert that cited files exist under the local data root. The final `answer_text` is assembled only from retrieved snippets.

#### Persistence and Logging

SQLite stores runs, per-node logs (latency, retries, success), and final answers. ChromaDB persists vector embeddings and metadata. On startup, any pending/running runs resume in background threads.

#### Extensions (Next Steps)

- Stronger extractor via prompt + parser or regex suites per metric
- Parallel branches for internal vs web retrieval, then merge+re-rank
