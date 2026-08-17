"""
chains.py
---------
Two ways to build the conversational RAG chain, both ported from the
notebook:

  create_conversational_retrieval_chain()  - LangChain's built-in
      ConversationalRetrievalChain. Simple, works well, less visibility
      into what's happening at each step.

  custom_conversational_retrieval_chain()  - the notebook's step-by-step
      LCEL (LangChain Expression Language) version, built manually from
      Runnables. More code, but transparent: you can see and modify each
      stage (condense question -> retrieve -> answer) independently.

Both are kept because they serve different purposes: the built-in chain
is the fast path for a working chatbot; the custom chain is the reference
implementation if you need to customize the pipeline further (e.g. add a
re-ranking step, log intermediate retrieved docs, or swap in a different
memory strategy per stage).
"""

from operator import itemgetter

from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain.schema import Document, format_document
from langchain_core.messages import get_buffer_string
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from config import get_logger
from memory import create_memory
from prompts import DEFAULT_DOCUMENT_PROMPT, answer_template, standalone_question_prompt

logger = get_logger(__name__)


def create_conversational_retrieval_chain(
    llm,
    condense_question_llm,
    retriever,
    chain_type: str = "stuff",
    language: str = "english",
    model_name: str = "gpt-3.5-turbo",
    openai_api_key: str = None,
):
    """Create a ConversationalRetrievalChain using LangChain's built-in class."""
    answer_prompt = ChatPromptTemplate.from_template(answer_template(language=language))
    memory = create_memory(model_name=model_name, openai_api_key=openai_api_key)

    chain = ConversationalRetrievalChain.from_llm(
        condense_question_prompt=standalone_question_prompt,
        combine_docs_chain_kwargs={"prompt": answer_prompt},
        condense_question_llm=condense_question_llm,
        memory=memory,
        retriever=retriever,
        llm=llm,
        chain_type=chain_type,
        verbose=False,
        return_source_documents=True,
    )

    logger.info("Conversational retrieval chain (built-in) created.")
    return chain, memory


def _combine_documents(docs, document_prompt=DEFAULT_DOCUMENT_PROMPT, document_separator="\n\n"):
    doc_strings = [format_document(doc, document_prompt) for doc in docs]
    return document_separator.join(doc_strings)


def custom_conversational_retrieval_chain(
    llm,
    condense_question_llm,
    retriever,
    language: str = "english",
    model_name: str = "gpt-3.5-turbo",
    openai_api_key: str = None,
):
    """
    Build the conversational retrieval chain step by step using LCEL
    Runnables, mirroring the notebook's custom_ConversationalRetrievalChain().
    """
    # 1. Memory
    memory = create_memory(model_name=model_name, openai_api_key=openai_api_key)

    # 2. Load chat history from memory as a Runnable step
    loaded_memory = RunnablePassthrough.assign(
        chat_history=RunnableLambda(memory.load_memory_variables) | itemgetter("chat_history"),
    )

    # 3. Condense the follow-up question + chat history into a standalone question
    condense_question_prompt = PromptTemplate(
        input_variables=["chat_history", "question"],
        template="""Given the following conversation and a follow up question,
rephrase the follow up question to be a standalone question, in the same language as the follow up question.

Chat History:
{chat_history}

Follow Up Input: {question}

Standalone question:""",
    )

    standalone_question_chain = {
        "standalone_question": {
            "question": lambda x: x["question"],
            "chat_history": lambda x: get_buffer_string(x["chat_history"]),
        }
        | condense_question_prompt
        | condense_question_llm
        | StrOutputParser(),
    }

    chain_question = loaded_memory | standalone_question_chain

    # 4. Retrieve documents using the standalone question
    retrieved_documents = {
        "docs": itemgetter("standalone_question") | retriever,
        "question": lambda x: x["standalone_question"],
    }

    # 5. Build the answer prompt's variables
    answer_prompt = ChatPromptTemplate.from_template(answer_template(language=language))
    answer_prompt_variables = {
        "context": lambda x: _combine_documents(docs=x["docs"]),
        "question": itemgetter("question"),
        "chat_history": itemgetter("chat_history"),
    }

    # 6. Load memory again (for chat_history), format the answer prompt, call the LLM
    chain_answer = {
        "answer": loaded_memory | answer_prompt_variables | answer_prompt | llm,
        "docs": lambda x: [Document(page_content=doc.page_content, metadata=doc.metadata) for doc in x["docs"]],
        "standalone_question": lambda x: x["question"],
    }

    # 7. Full pipeline
    conversational_retriever_chain = chain_question | retrieved_documents | chain_answer

    logger.info("Conversational retrieval chain (custom LCEL) created.")
    return conversational_retriever_chain, memory
