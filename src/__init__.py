"""Document Intelligence RAG - LangChain + Pinecone pipeline for technical Q&A."""

from .document_processor import DocumentProcessor
from .vector_store import VectorStoreManager
from .rag_chain import TechnicalQAChain, FastTechnicalQAChain
def __getattr__(name: str):
    if name == "DocumentIntelligenceRAG":
        from .main import DocumentIntelligenceRAG

        return DocumentIntelligenceRAG
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__version__ = "1.0.0"
__all__ = [
    "DocumentProcessor",
    "VectorStoreManager",
    "TechnicalQAChain",
    "FastTechnicalQAChain",
    "DocumentIntelligenceRAG"
]
