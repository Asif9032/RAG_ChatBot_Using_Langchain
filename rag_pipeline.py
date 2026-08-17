"""
rag_pipeline.py
----------------
Orchestrates the full retrieval pipeline: load/split documents (or skip,
if reusing an existing vectorstore), embed, create/load the Chroma
vectorstore, and wrap it in the requested retriever type.

This is a fixed, corrected port of the notebook's retrieval_blocks().
Two real bugs in the original are fixed here:

  1. `vector_store = create_vectorstore(...)` — since create_vectorstore()
     returned a tuple (vector_store, new_vectorstore_name), this line
     silently assigned the whole tuple to `vector_store`, not just the
     vectorstore object. Downstream calls like `vector_store._collection`
     would then fail because `vector_store` was actually a 2-tuple.
     Fixed by unpacking: `vector_store, _ = create_vectorstore(...)`.

  2. The bare `except Exception as e: print(e)` swallowed every error
     (including the two bugs above) and returned None with no traceback,
     making failures very hard to diagnose. Fixed by logging the full
     exception and re-raising, so callers can actually see and handle
     failures.
"""

from pathlib import Path

from document_loader import load_documents, split_documents
from embeddings import select_embeddings_model
from retrievers import cohere_rerank_retriever, compression_retriever, vectorstore_backed_retriever
from vectorstore import create_vectorstore as _create_vectorstore
from vectorstore import load_vectorstore

from config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, TMP_DIR, get_logger

logger = get_logger(__name__)


def build_retriever(
    create_new_vectorstore: bool,
    llm_service: str,
    api_key: str,
    vectorstore_name: str,
    source_dir: Path = TMP_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    retriever_type: str = "Vectorstore_backed_retriever",
    base_retriever_search_type: str = "similarity",
    base_retriever_k: int = 10,
    base_retriever_score_threshold: float = None,
    compression_retriever_k: int = 16,
    cohere_api_key: str = None,
    cohere_model: str = "rerank-multilingual-v2.0",
    cohere_top_n: int = 8,
):
    """
    Build a retriever end to end.

    If create_new_vectorstore is True: loads documents from source_dir,
    splits them, embeds them, and creates a new persisted Chroma
    vectorstore. Otherwise, loads an existing vectorstore by name.

    retriever_type: one of "Vectorstore_backed_retriever",
        "Contextual_compression", "Cohere_reranker".
    """
    embeddings = select_embeddings_model(llm_service, api_key)

    if create_new_vectorstore:
        documents = load_documents(source_dir)
        chunks = split_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        # NOTE: create_vectorstore returns a (vector_store, name) tuple —
        # unpack it, don't assign the tuple directly (see module docstring, bug #1).
        vector_store, _ = _create_vectorstore(embeddings=embeddings, documents=chunks, vectorstore_name=vectorstore_name)
    else:
        vector_store = load_vectorstore(embeddings=embeddings, vectorstore_name=vectorstore_name)

    base_retriever = vectorstore_backed_retriever(
        vector_store,
        search_type=base_retriever_search_type,
        k=base_retriever_k,
        score_threshold=base_retriever_score_threshold,
    )

    if retriever_type == "Vectorstore_backed_retriever":
        retriever = base_retriever
    elif retriever_type == "Contextual_compression":
        retriever = compression_retriever(embeddings=embeddings, base_retriever=base_retriever, k=compression_retriever_k)
    elif retriever_type == "Cohere_reranker":
        if not cohere_api_key:
            raise ValueError("cohere_api_key is required for retriever_type='Cohere_reranker'.")
        retriever = cohere_rerank_retriever(
            base_retriever=base_retriever, cohere_api_key=cohere_api_key, cohere_model=cohere_model, top_n=cohere_top_n
        )
    else:
        raise ValueError(
            f"Unknown retriever_type '{retriever_type}'. "
            "Must be 'Vectorstore_backed_retriever', 'Contextual_compression', or 'Cohere_reranker'."
        )

    logger.info(
        "%s ready. Vectorstore '%s' (%s embeddings) has %d chunks.",
        retriever_type, vectorstore_name, llm_service, vector_store._collection.count(),
    )
    return retriever
