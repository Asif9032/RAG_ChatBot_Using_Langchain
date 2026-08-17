"""
vectorstore.py
--------------
Create and load a Chroma vector database.

BUG FIX vs. the original notebook: cell 34's create_vectorstore() ended
with `return vector_store, new_vectorstore_name` — but new_vectorstore_name
was never defined anywhere in that function or the notebook. Calling it as
written raises `NameError: name 'new_vectorstore_name' is not defined` the
moment it's invoked. Fixed below to return the vectorstore and the name
that was actually passed in.
"""

from pathlib import Path

from langchain_community.vectorstores import Chroma

from config import LOCAL_VECTOR_STORE_DIR, get_logger

logger = get_logger(__name__)


def create_vectorstore(embeddings, documents: list, vectorstore_name: str):
    """
    Create a Chroma vector database from a list of (already-chunked)
    documents, embed them, and persist to disk.

    Returns (vector_store, vectorstore_name).
    """
    if not documents:
        raise ValueError("Cannot create a vectorstore from an empty document list.")

    persist_directory = str(LOCAL_VECTOR_STORE_DIR / vectorstore_name)
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory,
    )
    logger.info(
        "Created vectorstore '%s' with %d chunks at %s",
        vectorstore_name, vector_store._collection.count(), persist_directory,
    )
    return vector_store, vectorstore_name


def load_vectorstore(embeddings, vectorstore_name: str):
    """Load a previously-persisted Chroma vectorstore from disk."""
    persist_directory = LOCAL_VECTOR_STORE_DIR / vectorstore_name
    if not persist_directory.exists():
        raise FileNotFoundError(
            f"No vectorstore found at {persist_directory}. "
            "Run ingest.py first, or set create_vectorstore=True."
        )

    vector_store = Chroma(
        persist_directory=str(persist_directory),
        embedding_function=embeddings,
    )
    logger.info(
        "Loaded vectorstore '%s' with %d chunks from %s",
        vectorstore_name, vector_store._collection.count(), persist_directory,
    )
    return vector_store
