# RAG using LangChain

A Retrieval-Augmented Generation (RAG) pipeline built with [LangChain](https://www.langchain.com/). It loads documents from a local `data/` folder, splits them into chunks, and converts those chunks into vector embeddings that can be stored and searched to ground an LLM's answers in your own content.

> **Status:** Work in progress. The ingestion and embedding stages are in place; the retrieval and answer-generation stages are still to be added.

## How it works

```
data/  ──►  Document Loader  ──►  Chunking  ──►  Embeddings  ──►  (Vector store)  ──►  (Retriever + LLM)
                                                                    planned             planned
```

1. **Load**: `load_all_documents("data")` reads every supported file in the `data/` directory into LangChain documents.
2. **Chunk**: `EmbeddingPipeline().chunk_documents(docs)` splits documents into smaller overlapping pieces suited for embedding.
3. **Embed**: `EmbeddingPipeline().embed_chunks(chunks)` converts each chunk into a vector representation.
4. **Retrieve & generate** *(planned)*: store the vectors, fetch the most relevant chunks for a query, and pass them to an LLM as context.

## Project structure

```
rag_using_langchain/
├── app.py             # Entry point: runs load -> chunk -> embed
├── src/               # Core modules (data loading, embedding pipeline)
├── notebook/          # Jupyter notebooks for experiments
├── pyproject.toml     # Project metadata and dependencies
├── requirements.txt   # pip-compatible dependency list
├── uv.lock            # Locked dependencies for uv
└── .python-version    # Pinned Python version
```

## Getting started

### Prerequisites

- Python (version pinned in `.python-version`)
- [uv](https://docs.astral.sh/uv/) (recommended) or `pip`

### Installation

```bash
git clone https://github.com/ybzwork/rag_using_langchain.git
cd rag_using_langchain
```

**Using uv (recommended):**

```bash
uv sync
```

**Using pip:**

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Add your documents

Create a `data/` folder in the project root and place your source files (PDFs, text files, etc.) inside it.

```bash
mkdir data
```

### Run

```bash
python app.py
```

This loads your documents, chunks them, generates embeddings, and prints the resulting vectors.

## Configuration

If your embedding or LLM provider needs an API key, create a `.env` file in the project root (keep it out of version control):

```
# Example, replace with the keys your chosen provider requires
API_KEY=your_key_here
```

## Roadmap

- [ ] Persist embeddings in a vector store (e.g. FAISS or Chroma)
- [ ] Add a retriever for semantic search over chunks
- [ ] Connect an LLM to generate answers from retrieved context
- [ ] Add a simple CLI or web interface for asking questions
- [ ] Add tests and example documents

## Tech stack

- Python
- LangChain
- uv for dependency management

## Author

**Yash Rajkumar Badwaik**, [@ybzwork](https://github.com/ybzwork)

## License

No license specified yet. Consider adding one (for example MIT) before sharing publicly.
