"""
embeddings.py
-------------
Selects and instantiates the embedding model for a given LLM provider.
Direct port of the notebook's select_embeddings_model(), with an added
explicit error for an unrecognized provider (the original silently left
`embeddings` undefined if LLM_service matched none of the if-branches).
"""

from config import get_logger

logger = get_logger(__name__)

SUPPORTED_PROVIDERS = ("OpenAI", "Google", "HuggingFace")


def select_embeddings_model(llm_service: str, api_key: str):
    """
    Connect to the embeddings API endpoint for the given provider.

    Parameters:
        llm_service: one of "OpenAI", "Google", "HuggingFace"
        api_key: the API key for that provider
    """
    if llm_service == "OpenAI":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model="text-embedding-ada-002", api_key=api_key)

    if llm_service == "Google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)

    if llm_service == "HuggingFace":
        from langchain_community.embeddings import HuggingFaceInferenceAPIEmbeddings

        return HuggingFaceInferenceAPIEmbeddings(api_key=api_key, model_name="thenlper/gte-large")

    raise ValueError(f"Unknown llm_service '{llm_service}'. Must be one of {SUPPORTED_PROVIDERS}.")
