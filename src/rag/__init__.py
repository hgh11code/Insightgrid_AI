# rag/__init__.py
from src.rag.rag_retriever import RagRetriever, RagRetrievalTool


def build_rag_tool(directory_path: str = "knowledge_base") -> RagRetrievalTool:
    """
    One-call setup: builds the index from the given directory and
    returns a ready-to-use crewai tool.
    """
    retriever = RagRetriever(collection_name="ev_knowledge_base")
    retriever.build_index(directory_path)
    return RagRetrievalTool(retriever=retriever)