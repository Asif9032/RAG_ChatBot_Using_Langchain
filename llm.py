"""
llm.py
------
Instantiate a chat LLM for one of the three supported providers.
Direct port of the notebook's instantiate_LLM(), with an explicit error
for an unrecognized provider instead of silently leaving `llm` undefined.
"""

from config import get_logger

logger = get_logger(__name__)


def instantiate_llm(llm_provider: str, api_key: str, temperature: float = 0.5, top_p: float = 0.95, model_name: str = None):
    """
    Instantiate a chat LLM in LangChain.

    Parameters:
        llm_provider: "OpenAI", "Google", or "HuggingFace"
        api_key: the API key for that provider
        model_name: e.g. "gpt-4o-mini", "gemini-1.5-flash", "mistralai/Mistral-7B-Instruct-v0.2"
        temperature: 0.0-1.0
        top_p: 0.0-1.0
    """
    if llm_provider == "OpenAI":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            api_key=api_key,
            model=model_name,
            temperature=temperature,
            model_kwargs={"top_p": top_p},
        )

    if llm_provider == "Google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            google_api_key=api_key,
            model=model_name,
            temperature=temperature,
            top_p=top_p,
            convert_system_message_to_human=True,
        )

    if llm_provider == "HuggingFace":
        from langchain_community.llms import HuggingFaceHub

        return HuggingFaceHub(
            repo_id=model_name,
            huggingfacehub_api_token=api_key,
            model_kwargs={
                "temperature": temperature,
                "top_p": top_p,
                "do_sample": True,
                "max_new_tokens": 1024,
            },
        )

    raise ValueError(f"Unknown llm_provider '{llm_provider}'. Must be 'OpenAI', 'Google', or 'HuggingFace'.")
