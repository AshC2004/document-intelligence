# RAG Pipeline for Technical Q&A

A Question & Answer system that uses Retrieval-Augmented Generation (RAG) to answer questions over technical documents using Python, LangChain, OpenAI embeddings/chat models, and Pinecone.

## What It Does

* **Document loading & chunking (`src/document_processor.py`):** Loads PDF (`PyPDFLoader`) or plain-text (`TextLoader`) documents from a directory and splits them into overlapping chunks using `RecursiveCharacterTextSplitter` (default `chunk_size=1000`, `chunk_overlap=200`).
* **Vector indexing & similarity search (`src/vector_store.py`):** Embeds chunks with OpenAI (`text-embedding-3-small` by default), stores them in a Pinecone serverless cosine-similarity index, and runs top-`k` similarity search.
* **Context formatting & source attribution (`src/rag_chain.py`):** Formats retrieved chunks with their `source` metadata (`Document i (Source: ...)`), invokes the LangChain LCEL prompt/LLM pipeline (`TechnicalQAChain` with Chain-of-Thought prompt or `FastTechnicalQAChain` with a concise prompt), and returns the answer, elapsed latency, and retrieved `Document` objects.

## How to Run

### Prerequisites

- Python 3.8+
- An OpenAI API key
- A Pinecone API key

### Installation

1. **Clone the project:**
   ```bash
   git clone https://github.com/AshC2004/document-intelligence.git
   cd document-intelligence
   ```

2. **Install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Set up your API keys:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and add your `OPENAI_API_KEY` and `PINECONE_API_KEY`.

### Usage

1. **Index documents:**
   Place PDF or TXT files inside `docs/`, then index them:
   ```python
   from src.main import DocumentIntelligenceRAG

   rag = DocumentIntelligenceRAG(use_fast_mode=True)
   rag.index_documents("docs", "**/*.txt")
   ```
   Or run `python example_usage.py 1`.

2. **Query documents interactively:**
   ```bash
   python -m src.main
   ```

3. **Run unit tests (offline):**
   ```bash
   pytest -q
   ```

## Project Structure

```
document-intelligence/
├── docs/                       # Sample technical documents
├── src/
│   ├── __init__.py             # Package exports
│   ├── document_processor.py   # PDF/text loading and recursive chunking
│   ├── vector_store.py         # Pinecone index management and similarity search
│   ├── rag_chain.py            # LCEL QA chains with source attribution
│   └── main.py                 # DocumentIntelligenceRAG facade and CLI entry point
├── tests/
│   └── test_rag.py             # Offline unit tests
├── example_usage.py            # Indexing, querying, and streaming examples
├── requirements.txt
└── setup.py
```
