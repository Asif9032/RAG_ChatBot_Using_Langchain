"""
ingest.py
---------
Standalone CLI to build (or rebuild) a vectorstore from a folder of
documents, without touching a notebook or the Streamlit app. This didn't
exist anywhere in the original notebook — the only way to (re)build a
vectorstore there was to run notebook cells in order.

Usage:
    python ingest.py --docs ./data/tmp --provider OpenAI --name my_docs_openai
    python ingest.py --docs ./my_pdfs --provider Google --name my_docs_google --chunk-size 1200
"""

import argparse

from config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, get_api_key, get_logger
from document_loader import load_documents, split_documents
from embeddings import select_embeddings_model
from vectorstore import create_vectorstore

logger = get_logger(__name__)

API_KEY_ENV_VAR = {
    "OpenAI": "OPENAI_API_KEY",
    "Google": "GOOGLE_API_KEY",
    "HuggingFace": "HUGGINGFACEHUB_API_TOKEN",
}


def main(docs_dir: str, provider: str, vectorstore_name: str, chunk_size: int, chunk_overlap: int):
    api_key = get_api_key(API_KEY_ENV_VAR[provider], required=True)

    logger.info("Loading documents from %s ...", docs_dir)
    documents = load_documents(docs_dir)
    if not documents:
        raise SystemExit(f"No .txt/.pdf/.csv/.docx files found under {docs_dir}. Nothing to ingest.")

    chunks = split_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    logger.info("Embedding and building vectorstore '%s' with %s ...", vectorstore_name, provider)
    embeddings = select_embeddings_model(provider, api_key)
    vector_store, _ = create_vectorstore(embeddings=embeddings, documents=chunks, vectorstore_name=vectorstore_name)

    print(f"\nDone. Vectorstore '{vectorstore_name}' now has {vector_store._collection.count()} chunks.")
    print(f"Use provider='{provider}' and vectorstore_name='{vectorstore_name}' to load it later.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into a Chroma vectorstore.")
    parser.add_argument("--docs", required=True, help="Directory containing .txt/.pdf/.csv/.docx files")
    parser.add_argument("--provider", required=True, choices=["OpenAI", "Google", "HuggingFace"], help="Embedding provider")
    parser.add_argument("--name", required=True, help="Name for the resulting vectorstore (also its folder name on disk)")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    args = parser.parse_args()

    main(args.docs, args.provider, args.name, args.chunk_size, args.chunk_overlap)
