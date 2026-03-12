## Financial Analyst Agent

FastAPI service powered by LangGraph to answer due-diligence questions grounded in a local mini-corpus.

### Features

- LangGraph agent with tools: doc_retriever, structured_extractor, validator, web_fetch (stub for web corpus)
- **Hybrid retrieval**: Combines TF-IDF + Mixtral embeddings via Groq API for best accuracy
- TF-IDF retriever with persisted index over `sevvy_mini_corpus_v1/data/internal` and `sevvy_mini_corpus_v1/data/web`
- SQLite persistence (runs, per-node logs, answers) and resumable runs
- FastAPI endpoints: `POST /runs`, `GET /runs/{id}`, `GET /answer/{id}`
- Pytest evaluator: schema validation and groundedness
- Dockerfile for containerized run

### 🚀 Quick Start (Docker)

1. Create a `.env` file with your Groq API key:

```bash
cp .env
# Edit .env and add your GROQ_API_KEY
```

Docker Compose automatically uses the `.env` file.

2. Build and run the container:

```bash
docker-compose up --build
```

3. To run in the background:

```bash
docker-compose up -d --build
```

4. View logs:

```bash
docker-compose logs -f
```

5. Stop the containers:

```bash
docker-compose down
```

**Data Persistence**: Both SQLite and ChromaDB data are stored in `./storage/` and mounted as volumes.

### 🛠️ Local Setup (Optional, for development)

1. Python 3.11+
2. Copy environment file and add your Groq API key:

```bash
cp .env
# Edit .env and add your GROQ_API_KEY
```

3. (Optional) Copy and customize configuration:

```bash
cp config.example config.local.py
# Edit config.local.py to override defaults
```

4. Install deps:

```bash
pip install -r requirements.txt
```

5. Run API:

```bash
python main.py
```

The server listens on `0.0.0.0:8000` by default.

### Environment Variables

- `GROQ_API_KEY`: Your Groq API key (required for hybrid retrieval)

### Usage

▶️ Demo Video: https://www.youtube.com/watch?v=jQmaIWIiVm8

You can test the API endpoints easily using the Swagger UI available at:

```
http://localhost:8000/docs
```

Alternatively, you can use curl:

Start a run:

```bash
curl -s -X POST http://localhost:8000/runs -H 'Content-Type: application/json' -d '{"question":"What was Company X's 2023 revenue and YoY growth vs 2022?"}'
```

Poll status:

```bash
curl -s http://localhost:8000/runs/{id}
```

Fetch answer:

```bash
curl -s http://localhost:8000/answer/{id}
```

### Tests

```bash
pytest -q
```

### Design Notes

See `docs/design.md` for a short overview of the graph design, chunking strategy, and grounding. For the detailed design, refer to `docs/Technical_Design.md`.
