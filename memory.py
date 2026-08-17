"""
memory.py
---------
Conversation memory. Direct port of the notebook's create_memory():
ConversationSummaryBufferMemory for gpt-3.5-turbo (needs an LLM call to
summarize older turns once the token limit is hit), plain
ConversationBufferMemory for everything else.
"""

from langchain.memory import ConversationBufferMemory, ConversationSummaryBufferMemory

from config import get_logger

logger = get_logger(__name__)


def create_memory(model_name: str = "gpt-3.5-turbo", openai_api_key: str = None, memory_max_token: int = None):
    """
    Creates a ConversationSummaryBufferMemory for gpt-3.5-turbo (requires
    openai_api_key, since summarizing older turns is itself an LLM call),
    or a ConversationBufferMemory for every other model.
    """
    if model_name == "gpt-3.5-turbo":
        if not openai_api_key:
            raise ValueError("openai_api_key is required for ConversationSummaryBufferMemory (model_name='gpt-3.5-turbo').")
        from langchain_openai import ChatOpenAI

        if memory_max_token is None:
            memory_max_token = 1024  # gpt-3.5-turbo's context window is 4096 tokens

        return ConversationSummaryBufferMemory(
            max_token_limit=memory_max_token,
            llm=ChatOpenAI(model_name="gpt-3.5-turbo", openai_api_key=openai_api_key, temperature=0.1),
            return_messages=True,
            memory_key="chat_history",
            output_key="answer",
            input_key="question",
        )

    return ConversationBufferMemory(
        return_messages=True,
        memory_key="chat_history",
        output_key="answer",
        input_key="question",
    )
