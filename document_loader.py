"""
document_loader.py
-------------------
Loads raw documents (txt, pdf, csv, docx) from a directory. This is a
direct port of the notebook's langchain_document_loader(), unchanged in
logic — DirectoryLoader already skips gracefully when no files of a given
type are present, so no bug fix was needed here, just relocation into a
reusable module.
"""

from pathlib import Path

from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter

from config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, get_logger

logger = get_logger(__name__)


def load_documents(source_dir: Path) -> list:
    """
    Load every .txt, .pdf, .csv, and .docx file under source_dir.
    Returns a list of langchain Document objects.
    """
    source_dir = Path(source_dir)
    if not source_dir.exists():
        raise FileNotFoundError(f"Document source directory does not exist: {source_dir}")

    documents = []

    loaders = [
        ("**/*.txt", TextLoader, {}),
        ("**/*.pdf", PyPDFLoader, {}),
        ("**/*.csv", CSVLoader, {"encoding": "utf8"}),
        ("**/*.docx", Docx2txtLoader, {}),
    ]

    for glob_pattern, loader_cls, loader_kwargs in loaders:
        loader = DirectoryLoader(
            source_dir.as_posix(),
            glob=glob_pattern,
            loader_cls=loader_cls,
            loader_kwargs=loader_kwargs or None,
            show_progress=False,
        )
        loaded = loader.load()
        logger.info("Loaded %d document(s) matching %s", len(loaded), glob_pattern)
        documents.extend(loaded)

    if not documents:
        logger.warning("No documents found under %s (looked for .txt/.pdf/.csv/.docx)", source_dir)

    return documents


def split_documents(
    documents: list,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list:
    """Split documents into overlapping chunks sized for the embedding/LLM context window."""
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = text_splitter.split_documents(documents=documents)
    logger.info("Split %d document(s) into %d chunk(s)", len(documents), len(chunks))
    return chunks
