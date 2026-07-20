#text_splitter.py
from dataclasses import dataclass, field
from typing import List

from src.rag.document_loader import Document as LoadedDocument


@dataclass
class Chunk:
    """A piece of a document, small enough to embed meaningfully."""
    content: str
    metadata: dict = field(default_factory=dict)


def split_documents(
    documents: List[LoadedDocument],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[Chunk]:
    """
    Splits each document's content into overlapping word-based chunks.

    Args:
        documents: LoadedDocument objects from document_loader.py
        chunk_size: approx number of words per chunk
        chunk_overlap: number of words repeated between consecutive chunks,
                       so a sentence split across a chunk boundary isn't lost

    Returns:
        List of Chunk objects, each tagged with its source document
        and its position (chunk_index) within that document.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    all_chunks: List[Chunk] = []

    for doc in documents:
        words = doc.content.split()
        if not words:
            continue

        start = 0
        chunk_index = 0

        while start < len(words):
            end = start + chunk_size
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)

            all_chunks.append(
                Chunk(
                    content=chunk_text,
                    metadata={
                        **doc.metadata,
                        "chunk_index": chunk_index,
                    },
                )
            )

            chunk_index += 1
            start += chunk_size - chunk_overlap  # step forward, leaving overlap

    return all_chunks