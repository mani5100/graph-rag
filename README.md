# Graph RAG

A Retrieval-Augmented Generation pipeline that turns a folder of PDF documents into a Neo4j knowledge graph and answers natural-language questions against it using an LLM.

## Features

- **PDF ingestion** — loads all PDFs from a directory page-by-page via `PyMuPDF4LLMLoader` ([loader.py](src/graph_rag/ingestion/loader.py)).
- **Chunking with audit log** — splits documents with `RecursiveCharacterTextSplitter` and writes a timestamped JSON log of every chunk to `logs/` ([splitter.py](src/graph_rag/ingestion/splitter.py)).
- **LLM-driven graph extraction** — converts text chunks into graph nodes/relationships using LangChain's `LLMGraphTransformer` against an OpenAI-compatible (Ollama) endpoint ([extractor.py](src/graph_rag/ingestion/extractor.py)).
- **Neo4j graph writer** — persists extracted graph documents into Neo4j with source tracking ([graph_writer.py](src/graph_rag/ingestion/graph_writer.py)).
- **Entity deduplication** — embeds entity node IDs, computes cosine similarity, and auto-merges near-duplicate nodes (via APOC `mergeNodes`) into two confidence zones — auto-merge and audit-merge — with a JSON audit log written on every run ([deduplication.py](src/graph_rag/deduplication.py)).
- **Query intent classification** — filters out-of-scope questions before touching the graph ([query_pipeline.py](src/graph_rag/query_pipeline.py)).
- **Multi-strategy query optimizer** — analyzes a question into intent/keywords/synonyms, builds several Cypher search strategies (subject, object, relation-type, intent-specific), executes and deduplicates results, then scores and ranks them ([query_optimizer.py](src/graph_rag/query/query_optimizer.py)).
- **Cached schema fetcher** — pulls node labels, relationship types, and sample entities from Neo4j and caches them in memory, with manual invalidation after ingestion ([schema_fetcher.py](src/graph_rag/query/schema_fetcher.py)).
- **LLM answer generation** — formats ranked graph facts into a prompt and generates a structured natural-language answer ([answer_generator.py](src/graph_rag/query/answer_generator.py)).
- **Interactive CLI** — `graph-rag` command to ingest documents or enter an interactive query loop ([main.py](src/graph_rag/main.py)).

## Tech Stack

- **Language:** Python 3.11+
- **Orchestration:** [LangChain](https://python.langchain.com/) (`langchain`, `langchain-community`, `langchain-experimental`, `langchain-openai`, `langchain-text-splitters`, `langchain-pymupdf4llm`)
- **Graph database:** [Neo4j](https://neo4j.com/) (`neo4j` driver, APOC plugin for node merging)
- **LLM inference:** OpenAI-compatible chat/embeddings API (used with [Ollama](https://ollama.com/) via `langchain_openai.ChatOpenAI` / `OpenAIEmbeddings`)
- **PDF parsing:** PyMuPDF / `langchain-pymupdf4llm`
- **Similarity / ML:** `scikit-learn` (cosine similarity), `numpy`
- **Config:** `python-dotenv`
- **Package management:** [uv](https://docs.astral.sh/uv/) (`pyproject.toml`, `uv.lock`)
- **Containerized services:** Docker Compose (Neo4j 5.18.0)

## Prerequisites

- Python 3.11 or later
- [uv](https://docs.astral.sh/uv/) package manager (or `pip`)
- Docker and Docker Compose (to run Neo4j)
- Access to an OpenAI-compatible LLM endpoint (e.g. a local or remote [Ollama](https://ollama.com/) server) that serves both a chat model and an embeddings model (`nomic-embed-text` is used for deduplication)

## Installation

1. Clone the repository:

   ```bash
   git clone <repository-url>
   cd graph-rag
   ```

2. Install dependencies with `uv`:

   ```bash
   uv sync
   ```

   Or with `pip`:

   ```bash
   pip install -e .
   ```

3. Start Neo4j via Docker Compose:

   ```bash
   docker compose up -d
   ```

## Configuration

Configuration is loaded from a `.env` file at the project root by [config.py](src/graph_rag/core/config.py).

| Variable         | Description                                                              | Default                        |
|------------------|----------------------------------------------------------------------------|---------------------------------|
| `PDF_DIR`        | Directory scanned for PDF files during ingestion                          | `./temp`                        |
| `OLLAMA_URL`     | Full URL of the chat-completions endpoint (OpenAI-compatible)             | *(none — required)*             |
| `OLLAMA_MODEL`   | Model name to request from the endpoint                                   | `llama3`                        |
| `NEO4J_URI`      | Bolt URI of the Neo4j instance                                            | `bolt://localhost:7687`         |
| `NEO4J_USER`     | Neo4j username                                                            | `neo4j`                         |
| `NEO4J_PASSWORD` | Neo4j password (must match `NEO4J_AUTH` in `docker-compose.yml`)          | `your_password`                 |

Example `.env`:

```env
PDF_DIR=./temp

OLLAMA_URL=http://localhost:11434/v1/chat/completions
OLLAMA_MODEL=llama3

NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
```

> **Note:** The Neo4j password in `docker-compose.yml` (`NEO4J_AUTH`) must match `NEO4J_PASSWORD` in your `.env`.

## Usage

Place PDF files in the directory pointed to by `PDF_DIR` (defaults to `./temp`), then run ingestion to build the knowledge graph:

```bash
graph-rag
```

This loads the PDFs, splits them into chunks, extracts a graph via the LLM, writes it to Neo4j, deduplicates similar entities, and invalidates the schema cache.

Then query the graph interactively:

```bash
graph-rag --query
```

```
Graph RAG - Query Mode (type 'exit' to quit)

Ask a question: What is the harassment policy?

Answer: ...
```

Both commands can also be run without installing the console script:

```bash
uv run python -m graph_rag.main
uv run python -m graph_rag.main --query
```

## Project Structure

```
graph-rag/
├── data/                        # Source PDF documents (HR policies, forms, etc.)
├── temp/                        # PDFs picked up for ingestion (PDF_DIR)
├── logs/                        # Chunk logs written during splitting
├── src/
│   └── graph_rag/
│       ├── main.py              # CLI entry point (ingest / query modes)
│       ├── query_pipeline.py    # Intent check → optimize → generate answer
│       ├── deduplication.py     # Entity embedding, similarity scoring, node merging
│       ├── core/
│       │   ├── config.py        # Environment-driven settings
│       │   └── exceptions.py    # Custom exception hierarchy
│       ├── ingestion/
│       │   ├── loader.py        # PDF loading
│       │   ├── splitter.py      # Chunking + chunk log
│       │   ├── extractor.py     # LLM graph extraction
│       │   └── graph_writer.py  # Neo4j persistence
│       └── query/
│           ├── schema_fetcher.py    # Cached Neo4j schema introspection
│           ├── query_optimizer.py   # Multi-strategy Cypher search & ranking
│           └── answer_generator.py  # LLM answer synthesis
├── docker-compose.yml           # Neo4j service definition
├── pyproject.toml               # Project metadata & dependencies
└── uv.lock                      # Locked dependency versions
```
