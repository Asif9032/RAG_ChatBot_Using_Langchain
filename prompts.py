"""
prompts.py
----------
Prompt templates used by the chain. The notebook defined answer_template()
twice (cells 76 and 105, identically) — consolidated here into one
definition that both chain-building approaches (the built-in
ConversationalRetrievalChain and the step-by-step custom chain) import.
"""

from langchain.prompts import PromptTemplate

STANDALONE_QUESTION_TEMPLATE = """Given the following conversation and a follow up question,
rephrase the follow up question to be a standalone question, in its original language.

Chat History:
{chat_history}

Follow Up Input: {question}

Standalone question:"""

standalone_question_prompt = PromptTemplate(
    input_variables=["chat_history", "question"],
    template=STANDALONE_QUESTION_TEMPLATE,
)


def answer_template(language: str = "english") -> str:
    """
    Template for the final answer generation step: pass the standalone
    question, chat history, and retrieved context to the LLM.
    """
    return f"""Answer the question at the end, using only the following context (delimited by <context></context>).
Your answer must be in the language at the end.

<context>
{{chat_history}}

{{context}}
</context>

Question: {{question}}

Language: {language}.
"""


DEFAULT_DOCUMENT_PROMPT = PromptTemplate.from_template(template="{page_content}")
