# Mini Analyst Agent - Technical Design Document

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Architecture Diagram](#2-architecture-diagram)
3. [Graph Design & Workflow](#3-graph-design--workflow)
4. [Chunking Strategy](#4-chunking-strategy)
5. [Grounding & Citation System](#5-grounding--citation-system)
6. [Retrieval & Embedding System](#6-retrieval--embedding-system)
7. [Fact Extraction & Validation](#7-fact-extraction--validation)
8. [Answer Generation](#8-answer-generation)
9. [Implementation Details](#9-implementation-details)
10. [Performance Considerations](#10-performance-considerations)

---

## 1. System Overview

The Mini Analyst Agent is an intelligent document analysis system that processes financial and business documents to answer specific questions with grounded, citable responses. The system combines traditional information retrieval with modern AI techniques to provide accurate, traceable answers.

### Key Components

- **Document Processor & Chunker**
- **Hybrid Retrieval Engine** (TF-IDF + Semantic Embeddings)
- **Fact Extraction & Validation Pipeline**
- **Answer Generation with Source Grounding**
- **Web Source Integration** (when required)

---

## 2. Architecture Diagram

### System Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    USER INTERFACE LAYER                  │
├──────────────────────────────────────────────────────────┤
│               FastAPI Web Server (Port 8000)             │
│                • /runs - Submit questions                │
│                • /answer/{id} - Get results              │
│                • /runs/{id} - Check status               │
└──────────────────────────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────┐
│                  ORCHESTRATION LAYER                     │
├──────────────────────────────────────────────────────────┤
│               LangGraph Workflow Engine                  │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐        │
│  │     Doc     │ │ Structured  │ │   Answer    │        │
│  │  Retriever  │ │  Extractor  │ │ Generator   │        │
│  └─────────────┘ └─────────────┘ └─────────────┘        │
└──────────────────────────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────┐
│                   PROCESSING LAYER                       │
├──────────────────────────────────────────────────────────┤
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐        │
│  │  Chunking   │ │  Retrieval  │ │  Embedding  │        │
│  │   Engine    │ │   Engine    │ │   Engine    │        │
│  └─────────────┘ └─────────────┘ └─────────────┘        │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐        │
│  │    Fact     │ │ Validation  │ │  Storage    │        │
│  │  Extractor  │ │   Engine    │ │  Engine     │        │
│  └─────────────┘ └─────────────┘ └─────────────┘        │
└──────────────────────────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────┐
│                      DATA LAYER                          │
├──────────────────────────────────────────────────────────┤
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐        │
│  │  Document   │ │  ChromaDB   │ │   SQLite    │        │
│  │   Corpus    │ │ Vector DB   │ │  Metadata   │        │
│  └─────────────┘ └─────────────┘ └─────────────┘        │
└──────────────────────────────────────────────────────────┘
```

---

## 3. Graph Design & Workflow

### Workflow Diagram

```
Question Input
      │
      ▼
┌─────────────┐
│   Submit    │ → Creates Run ID & Status
│  Question   │
└─────────────┘
      │
      ▼
┌─────────────┐
│  Document   │ → Retrieves relevant chunks
│  Retriever  │   using hybrid scoring
└─────────────┘
      │
      ▼
┌─────────────┐
│ Structured  │ → Extracts facts from chunks
│  Extractor  │
└─────────────┘
      │
      ▼
┌─────────────┐
│  Validator  │ → Validates fact quality
└─────────────┘
      │
      ▼
┌─────────────┐
│  Web Fetch  │ → Optional: fetches web
│             │   sources if required
└─────────────┘
      │
      ▼
┌─────────────┐
│   Answer    │ → Generates focused answer
│  Generator  │   with source citations
└─────────────┘
      │
      ▼
┌─────────────┐
│    Store    │ → Saves results to database
│   Results   │
└─────────────┘
```

### State Transition Diagram

```
┌──────────┐      ┌──────────┐      ┌──────────┐
│ Initial  │ ───▶ │Retrieved │ ───▶ │  Facts   │
│Question  │      │ Chunks   │      │Extracted │
└──────────┘      └──────────┘      └──────────┘
                                         │
                                         ▼
┌─────────────┐                 ┌─────────────┐
│   Answer    │ ◀─────────────  │ Validated   │
│ Generated   │                 │   Facts     │
└─────────────┘                 └─────────────┘
```

---

## 4. Chunking Strategy

### Chunking Process Diagram

```
Raw Document
      │
      ▼
┌─────────────┐
│    Text     │ → Read file content
│ Extraction  │   (CSV, JSON, TXT, etc.)
└─────────────┘
      │
      ▼
┌─────────────┐
│  Sentence   │ → Split into sentences
│Segmentation │   respecting punctuation
└─────────────┘
      │
      ▼
┌─────────────┐
│   Smart     │ → Create chunks with
│  Chunking   │   overlap strategy
└─────────────┘
      │
      ▼
┌─────────────┐
│  Metadata   │ → Add source tracking
│  Addition   │
└─────────────┘
```

### Chunking Algorithm Details

**Chunking Parameters:**

- **Chunk Size:** 800 characters (configurable)
- **Overlap:** 120 characters (15% overlap)
- **Sentence Boundary Respect:** Yes
- **Long Sentence Handling:** Split by commas if >600 chars

**Chunk Structure:**

```
┌──────────────────────────────────────────────────────────┐
│ Chunk ID: {source_id}_{chunk_index}                     │
│ Source: internal/01_company_x_financials_annual.csv     │
│ Path: /path/to/original/file                            │
│ Text: "2023 | EUR | 630.0\n2022 | EUR | 560.0"         │
│ chunk_index: 0         │
└──────────────────────────────────────────────────────────┘
```

### File Type Handling

**CSV Files:**

```
Header: "year | currency | revenue_millions"
Row 1: "2023 | EUR | 630"
Row 2: "2022 | EUR | 560"
→ Chunk: "year | currency | revenue_millions\n2023 | EUR | 630\n2022 | EUR | 560"
```

**JSON Files:**

```
Original: {"company": "AlphaSoft", "revenue": "150M"}
→ Chunk: '{"company": "AlphaSoft", "revenue": "150M"}'
```

**TXT Files:**

```
Original: "European SaaS Market CAGR 2020-2024: 12%"
→ Chunk: "European SaaS Market CAGR 2020-2024: 12%"
```

---

## 5. Grounding & Citation System

### Citation Flow Diagram

```
Document Chunk
      │
      ▼
┌─────────────┐
│    Fact     │ → Extract structured fact
│ Extraction  │   with source reference
└─────────────┘
      │
      ▼
┌─────────────┐
│   Source    │ → Create SourceRef object
│ Reference   │   with metadata
└─────────────┘
      │
      ▼
┌─────────────┐
│ Validation  │ → Verify source exists
│ & Storage   │   & store in database
└─────────────┘
```

### Source Reference Structure

```json
{
  "source_id": "internal/01_company_x_financials_annual.csv",
  "path": "/full/path/to/file",
  "chunk_index": 0,
  "char_start": 0,
  "char_end": 119,
  "score": 0.265
}
```

### Grounding Validation

**Grounding Checks:**

1. **File Existence:** Verify source file exists in corpus
2. **Character Bounds:** Validate char_start/char_end
3. **Source Integrity:** Check source_id matches path
4. **Score Quality:** Validate retrieval score > threshold

### Example Grounded Fact

```json
{
  "company": "Company X",
  "metric": "revenue",
  "period": "2023",
  "value": "630.0",
  "unit": "EUR millions",
  "source_refs": [
    {
      "source_id": "internal/01_company_x_financials_annual.csv",
      "path": "/path/to/file.csv",
      "chunk_index": 0,
      "char_start": 0,
      "char_end": 119,
      "score": 0.265
    }
  ]
}
```

---

## 6. Retrieval & Embedding System

### Hybrid Retrieval Diagram

```
Query Input
      │
      ▼
┌─────────────┐
│   TF-IDF    │ → Traditional text similarity
│   Scoring   │   using sklearn
└─────────────┘
      │
      ▼
┌─────────────┐
│  Semantic   │ → Groq API embeddings
│   Search    │   stored in ChromaDB
└─────────────┘
      │
      ▼
┌─────────────┐
│   Hybrid    │ → Combine scores with
│   Scoring   │   question-specific weights
└─────────────┘
      │
      ▼
┌─────────────┐
│  Keyword    │ → Boost scores for
│  Boosting   │   relevant keywords
└─────────────┘
      │
      ▼
┌─────────────┐
│  Quality    │ → Filter low-quality
│  Filtering  │   results (score < 0.1)
└─────────────┘
```

**Keyword Boosting:**

```
For each query word > 3 characters:
  if word in chunk_text:
    score += 0.1

Maximum boost: 0.3
```

### Embedding Pipeline

**ChromaDB Integration:**

1. Initialize ChromaDB client
2. Create/load collection "chunks"
3. Generate embeddings via Groq API
4. Store in ChromaDB with metadata
5. Query using cosine similarity
6. Convert distances to scores (1.0 - distance)

---

## 7. Fact Extraction & Validation

### Extraction Pipeline Diagram

```
Retrieved Chunks
      │
      ▼
┌─────────────┐
│  Question   │ → Analyze question type
│  Analysis   │   (financial, competitor, market, etc.)
└─────────────┘
      │
      ▼
┌─────────────┐
│  Selective  │ → Only parse relevant
│   Parsing   │   data types
└─────────────┘
      │
      ▼
┌─────────────┐
│    Fact     │ → Create structured
│  Creation   │   facts with metadata
└─────────────┘
      │
      ▼
┌─────────────┐
│ Validation  │ → Check quality &
│  Pipeline   │   relevance
└─────────────┘
```

### Fact Validation Rules

**Quality Checks:**

1. **Duplicate Detection:**

   - Check for exact duplicate facts
   - Remove duplicates, log warnings

2. **Completeness Validation:**

   - Required fields present
   - Value ranges reasonable

3. **Source Validation:**

   - Source references exist
   - Chunk bounds valid
   - Retrieval scores acceptable

4. **Relevance Validation:**
   - Facts answer the question
   - No irrelevant information
   - Source types appropriate

---

## 8. Answer Generation

### Answer Templates

**Financial Questions:**

```
Template: "Company X {period} revenue: {value} {unit}.
YoY vs {base_period}: {yoy_value}%."

Example: "Company X 2023 revenue: 630.0 EUR millions.
YoY vs 2022: 12.5%."
```

**Competitor Questions:**

```
Template: "Top competitors identified: {competitor_list}."

Example: "Top competitors identified: AlphaSoft (market
leader, 150M revenue), BetaWare (established,
120M revenue)."
```

**Market Questions:**

```
Template: "EU SaaS CAGR {period}: {value}%.
{outlook_info}"

Example: "EU SaaS CAGR 2020–2024: 12%. Note: 2025–2027
outlook data not available in current corpus."
```

---

## 9. Implementation Details

### Code Architecture

```
app/
├── __init__.py
├── api.py                # FastAPI endpoints
├── config.py             # Configuration management
├── db.py                 # Database operations
├── embeddings.py         # ChromaDB + Groq integration
├── extractors.py         # Fact extraction logic
├── graph.py              # LangGraph workflow
├── retriever.py          # Hybrid retrieval engine
├── schemas.py            # Data models
└── validators.py         # Validation rules

main.py                   # Application entry point
requirements.txt          # Dependencies
docker-compose.yml        # Container orchestration
```

---

## 10. Performance Considerations

### Error Handling & Resilience

**Fault Tolerance:**

1. **Graceful Degradation:**

   - Fallback to TF-IDF if embeddings fail
   - Partial results if some sources unavailable

2. **Retry Mechanisms:**

   - Exponential backoff for API calls
   - Graceful timeout handling

3. **Data Validation:**
   - Output quality checks

---

## Conclusion

The Mini Analyst Agent represents a sophisticated approach to document analysis that combines traditional information retrieval techniques with modern AI capabilities. The system's strength lies in its:

- **Robust grounding system** that provides traceable citations
- **Hybrid retrieval approach** that improves quality
- **Comprehensive validation pipeline** that ensures data quality
- **Scalable architecture** that can handle growing document corpora

The implementation demonstrates best practices in:

- Modular design with clear separation of concerns
- Comprehensive error handling and validation
- Scalable architecture for production deployment

This design ensures that users receive accurate, relevant, and properly grounded answers to their business intelligence questions while maintaining system performance and reliability.
