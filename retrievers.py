"""
retrievers.py
-------------
Three retriever strategies, ported from the notebook:

  1. vectorstore_backed_retriever  - plain similarity/MMR search
  2. compression_retriever          - splits, dedupes, filters, reorders
  3. cohere_rerank_retriever        - reranks via Cohere's rerank endpoint
"""

from config import get_logger

logger = get_logger(__name__)


def vectorstore_backed_retriever(vectorstore, search_type="similarity", k=4, score_threshold=None):
    """
    Wrap a Chroma vectorstore as a retriever.

    Parameters:
        search_type: "similarity" (default), "mmr", or "similarity_score_threshold"
        k: number of documents to return (default 4)
        score_threshold: minimum relevance score, used only with
            search_type="similarity_score_threshold"
    """
    search_kwargs = {}
    if k is not None:
        search_kwargs["k"] = k
    if score_threshold is not None:
        search_kwargs["score_threshold"] = score_threshold

    return vectorstore.as_retriever(search_type=search_type, search_kwargs=search_kwargs)


def compression_retriever(embeddings, base_retriever, chunk_size=500, k=16, similarity_threshold=None):
    """
    Wrap base_retriever in a ContextualCompressionRetriever that:
      1. splits retrieved docs into smaller chunks,
      2. removes near-duplicate chunks,
      3. filters to the k most relevant chunks,
      4. reorders so the most relevant chunks sit at the start/end of the
         context (mitigates the "lost in the middle" effect for long
         contexts).
    """
    from langchain.retrievers import ContextualCompressionRetriever
    from langchain.retrievers.document_compressors import DocumentCompressorPipeline, EmbeddingsFilter
    from langchain.text_splitter import CharacterTextSplitter
    from langchain_community.document_transformers import EmbeddingsRedundantFilter, LongContextReorder

    splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=0, separator=". ")
    redundant_filter = EmbeddingsRedundantFilter(embeddings=embeddings)
    relevant_filter = EmbeddingsFilter(embeddings=embeddings, k=k, similarity_threshold=similarity_threshold)
    reordering = LongContextReorder()

    pipeline_compressor = DocumentCompressorPipeline(
        transformers=[splitter, redundant_filter, relevant_filter, reordering]
    )
    return ContextualCompressionRetriever(base_compressor=pipeline_compressor, base_retriever=base_retriever)


def cohere_rerank_retriever(base_retriever, cohere_api_key, cohere_model="rerank-multilingual-v2.0", top_n=8):
    """Wrap base_retriever with a Cohere Rerank compressor."""
    from langchain.retrievers import ContextualCompressionRetriever
    from langchain.retrievers.document_compressors import CohereRerank

    compressor = CohereRerank(cohere_api_key=cohere_api_key, model=cohere_model, top_n=top_n)
    return ContextualCompressionRetriever(base_compressor=compressor, base_retriever=base_retriever)


RETRIEVER_TYPES = ("Vectorstore_backed_retriever", "Contextual_compression", "Cohere_reranker")
