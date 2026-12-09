# RAG using LangChain: Document Ingestion Pipeline

A hands-on implementation of the **ingestion layer of a Retrieval-Augmented Generation (RAG) system** built with [LangChain](https://www.langchain.com/). The project covers how raw files become structured `Document` objects, how they are split into retrieval-friendly chunks, and how those chunks are embedded for semantic search.

> **Status:** Work in progress. Load, chunk and embed are implemented; vector storage, retrieval and LLM answer generation are on the roadmap.

## Pipeline

```
Raw sources ──► Document Loaders ──► Document objects ──► Text Splitters ──► Chunks ──► Embeddings
(PDF, CSV,        (PyPDFLoader,       page_content +       (Recursive,        (metadata     (vectors for
 web, dirs)        CSVLoader, ...)     metadata              Token, ...)        preserved)    semantic search)
```

## Core concepts

### 1. The LangChain `Document`

Every piece of content in the pipeline is a `Document` with two parts:

| Field | Type | Purpose |
|---|---|---|
| `page_content` | `str` | The text that gets embedded and searched |
| `metadata` | `dict` | Filtering, tracking and context (JSON-serializable) |

```python
from langchain.schema import Document

doc = Document(
    page_content="RAG is a technique...",
    metadata={"source": "chapter1.pdf", "page": 5, "timestamp": "2024-01-15"},
)
```

Typical metadata fields: `source`, `page` / `chunk_id`, `timestamp`, `author`, `category`, `language`. Custom fields (for example `department`, `version`, `keywords`) can be added per use case.

**Best practices followed:** keep content focused and coherent, strip unnecessary formatting before storage, and respect chunk size limits (typically 500 to 2000 tokens).

### 2. Document loaders

Loaders convert different sources into `Document` objects.

| Loader | Source |
|---|---|
| `PyPDFLoader` | PDF files |
| `CSVLoader` | CSV files |
| `WebBaseLoader` | Web pages |
| `DirectoryLoader` | Whole folders of files |

LangChain also provides loaders for JSON, plain text, Notion, Google Drive, Slack, S3, YouTube, Wikipedia, arXiv, Confluence and more.

```python
from langchain.document_loaders import PyPDFLoader

documents = PyPDFLoader("file.pdf").load()
```

### 3. Text splitters (document transformers)

Splitters break long documents into chunks; each chunk is a new `Document` that **keeps the parent's metadata**.

| Splitter | Splits by |
|---|---|
| `CharacterTextSplitter` | Fixed character count with overlap |
| `RecursiveCharacterTextSplitter` | Hierarchy of separators (`\n\n`, `\n`, space) |
| `TokenTextSplitter` | Model token count |
| `SemanticChunker` | Meaning, using embedding similarity breakpoints |

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(documents)
```

### 4. Embeddings

Each chunk is converted into a vector so that semantically similar text can be found by similarity search. See `app.py` for the end-to-end run.

## Project structure

```
rag_using_langchain/
├── app.py             # Entry point: load -> chunk -> embed
├── src/               # Data loading and embedding pipeline modules
├── notebook/          # Notebooks exploring Documents, loaders and splitters
├── pyproject.toml     # Project metadata and dependencies
├── requirements.txt   # pip-compatible dependency list
├── uv.lock            # Locked dependencies for uv
└── .python-version    # Pinned Python version
```

## Getting started

```bash
git clone https://github.com/ybzwork/rag_using_langchain.git
cd rag_using_langchain

# Recommended
uv sync

# Or with pip
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a `data/` folder in the project root, add your source files, then run:

```bash
python app.py
```

If your embedding or LLM provider needs an API key, put it in a `.env` file (never commit it).

## Roadmap

- [ ] Persist embeddings in a vector store (FAISS or Chroma)
- [ ] Add a retriever for semantic search over chunks
- [ ] Connect an LLM to generate answers from retrieved context
- [ ] Add a CLI or web interface for asking questions
- [ ] Evaluate chunk size and overlap choices on sample documents

## Tech stack

Python, LangChain, uv

## Author

**Yash Rajkumar Badwaik**, [@ybzwork](https://github.com/ybzwork)
