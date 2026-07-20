# rag/document_loader.py
import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class Document:
    """
    Lightweight container for a loaded document.
    Kept dependency-free (no langchain requirement) so this module
    works standalone. text_splitter.py will consume this class.
    """
    content: str
    metadata: dict = field(default_factory=dict)


def load_documents(directory_path: str, extensions: tuple = (".txt",)) -> List[Document]:
    """
    Loads all files with the given extensions from a directory into
    Document objects, one per file.

    Args:
        directory_path: folder to load files from (e.g. "knowledge_base")
        extensions: file extensions to include, e.g. (".txt",)

    Returns:
        List of Document objects, each with .content (raw text) and
        .metadata (currently just source filename/path).
    """
    if not os.path.isdir(directory_path):
        raise FileNotFoundError(f"Directory not found: {directory_path}")

    documents: List[Document] = []

    for filename in sorted(os.listdir(directory_path)):
        if not filename.lower().endswith(extensions):
            continue

        file_path = os.path.join(directory_path, filename)

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
        except Exception as e:
            print(f"Warning: could not read {file_path}: {e}")
            continue

        if not text.strip():
            print(f"Warning: {filename} is empty, skipping.")
            continue

        documents.append(
            Document(
                content=text,
                metadata={
                    "source": filename,
                    "file_path": file_path,
                },
            )
        )

    if not documents:
        print(f"Warning: no documents loaded from {directory_path}")

    return documents