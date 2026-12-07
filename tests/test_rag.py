"""Offline unit tests for Document Intelligence RAG."""

from pathlib import Path
import sys
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from langchain_core.documents import Document
    from langchain_core.runnables import RunnableLambda
except ImportError:
    from langchain.schema import Document
    from langchain.schema.runnable import RunnableLambda

from src.document_processor import DocumentProcessor
from src.main import DocumentIntelligenceRAG
from src.rag_chain import FastTechnicalQAChain, TechnicalQAChain


def test_document_processor_chunking():
    processor = DocumentProcessor(chunk_size=120, chunk_overlap=20)
    docs = [
        Document(
            page_content=("Architecture overview paragraph.\n\n" * 10),
            metadata={"source": "docs/example_architecture.txt"},
        )
    ]
    chunks = processor.chunk_documents(docs)

    assert len(chunks) > 1
    assert all(len(c.page_content) <= 120 for c in chunks)
    assert all(c.metadata["source"] == "docs/example_architecture.txt" for c in chunks)


def test_document_processor_config_validation():
    with pytest.raises(ValueError):
        DocumentProcessor(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        DocumentProcessor(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        DocumentProcessor(chunk_size=100, chunk_overlap=-5)


def test_rag_config_and_single_retrieval(monkeypatch):
    monkeypatch.setenv("PINECONE_INDEX_NAME", "custom-test-index")
    monkeypatch.setenv("CHUNK_SIZE", "500")
    monkeypatch.setenv("CHUNK_OVERLAP", "50")

    rag = DocumentIntelligenceRAG(use_fast_mode=True)
    assert rag.index_name == "custom-test-index"
    assert rag.chunk_size == 500
    assert rag.chunk_overlap == 50
    assert rag.doc_processor.chunk_size == 500

    mock_vs = MagicMock()
    sample_doc = Document(
        page_content="The API uses OAuth 2.0 + JWT for authentication.",
        metadata={"source": "docs/example_architecture.txt"},
    )
    mock_vs.similarity_search.return_value = [sample_doc]

    fake_llm = RunnableLambda(lambda _prompt: "OAuth 2.0 with JWT tokens.")
    rag.qa_chain = FastTechnicalQAChain(vectorstore=mock_vs, llm=fake_llm)

    result = rag.query("What authentication method does the API use?", verbose=False)

    assert result["answer"] == "OAuth 2.0 with JWT tokens."
    assert result["documents"] == [sample_doc]
    assert result["latency"] >= 0
    # Verify single retrieval path (no duplicate similarity_search call)
    mock_vs.similarity_search.assert_called_once_with(
        "What authentication method does the API use?", k=3
    )


def test_format_docs_includes_source_attribution():
    mock_vs = MagicMock()
    fake_llm = RunnableLambda(lambda _prompt: "ok")
    chain = TechnicalQAChain(vectorstore=mock_vs, llm=fake_llm, k=2)

    formatted = chain._format_docs(
        [
            Document(page_content="First chunk", metadata={"source": "a.txt"}),
            Document(page_content="Second chunk", metadata={}),
        ]
    )
    assert "Document 1 (Source: a.txt):\nFirst chunk" in formatted
    assert "Document 2 (Source: Unknown):\nSecond chunk" in formatted
