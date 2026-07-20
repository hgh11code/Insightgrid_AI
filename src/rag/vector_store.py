# rag/vector_store.py
import chromadb
from chromadb.utils import embedding_functions
from typing import List

from src.rag.text_splitter import Chunk


class VectorStore:
    """
    Thin wrapper around a Chroma collection. Handles embedding chunks
    on insert, and returning similarity-ranked matches on query.
    """

    def __init__(self, collection_name: str = "knowledge_base", persist_directory: str = None):
        if persist_directory:
            self.client = chromadb.PersistentClient(path=persist_directory)
        else:
            self.client = chromadb.Client()  # in-memory, resets each run

        self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()

        # get_or_create avoids errors on repeated runs with the same collection name
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
        )

    def add_chunks(self, chunks: List[Chunk]) -> None:
        if not chunks:
            return

        documents = [c.content for c in chunks]
        metadatas = [c.metadata for c in chunks]
        # Chroma requires unique string ids — build from source + chunk_index
        ids = [
            f"{c.metadata.get('source', 'doc')}_{c.metadata.get('chunk_index', i)}"
            for i, c in enumerate(chunks)
        ]

        self.collection.add(documents=documents, metadatas=metadatas, ids=ids)

    def query(self, query_text: str, top_k: int = 5) -> dict:
        """
        Returns Chroma's raw query result dict, with keys like
        'documents', 'metadatas', 'distances' — each a list of lists
        (one inner list per query; we only ever send one query at a time).
        """
        return self.collection.query(query_texts=[query_text], n_results=top_k)