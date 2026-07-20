# rag/rag_retriever.py
from dataclasses import dataclass, field
from typing import List

from src.rag.document_loader import load_documents
from src.rag.text_splitter import split_documents
from src.rag.vector_store import VectorStore


@dataclass
class RetrievedChunk:
    """A chunk returned from a similarity search, with its match score."""
    content: str
    metadata: dict = field(default_factory=dict)
    score: float = None  # lower distance = more similar, for Chroma's default metric


class RagRetriever:
    """
    Builds a searchable index from a directory of documents, and answers
    queries against it. Call build_index() once at startup, then retrieve()
    per query.
    """

    def __init__(self, collection_name: str = "knowledge_base", persist_directory: str = None):
        self.vector_store = VectorStore(
            collection_name=collection_name,
            persist_directory=persist_directory,
        )
        self._indexed = False

    def build_index(self, directory_path: str, chunk_size: int = 500, chunk_overlap: int = 50) -> None:
        documents = load_documents(directory_path)
        if not documents:
            raise ValueError(f"No documents found in {directory_path}, cannot build index.")

        chunks = split_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.vector_store.add_chunks(chunks)
        self._indexed = True

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        if not self._indexed:
            raise RuntimeError("Index not built yet. Call build_index() first.")

        results = self.vector_store.query(query, top_k=top_k)

        retrieved: List[RetrievedChunk] = []
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for content, metadata, distance in zip(documents, metadatas, distances):
            retrieved.append(RetrievedChunk(content=content, metadata=metadata, score=distance))

        return retrieved
    

# --- crewai tool wrapper ---
from crewai.tools import BaseTool
from pydantic import BaseModel, Field


class RagRetrievalInput(BaseModel):
    query: str = Field(..., description="The question or topic to search the knowledge base for")


class RagRetrievalTool(BaseTool):
    name: str = "RAG Retrieval Tool"
    description: str = (
        "Searches the internal knowledge base (Tata Motors, Mahindra, Indian EV market, "
        "and EV policy documents) using semantic search and returns the most relevant passages."
    )
    args_schema: type[BaseModel] = RagRetrievalInput
    retriever: RagRetriever = None  # injected at construction time

    def __init__(self, retriever: RagRetriever, **kwargs):
        super().__init__(**kwargs)
        self.retriever = retriever

    def _run(self, query: str) -> str:
        results = self.retriever.retrieve(query, top_k=5)
        if not results:
            return f"No relevant information found for query: '{query}'"

        formatted = []
        for r in results:
            source = r.metadata.get("source", "unknown")
            formatted.append(f"[Source: {source}]\n{r.content}")

        return "\n\n---\n\n".join(formatted)