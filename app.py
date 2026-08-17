"""
app.py
------
The Streamlit RAG chatbot application. The notebook (section 15) shows a
screenshot of an app matching this description ("in the sidebar, select
the LLM provider, choose an LLM, adjust parameters, and insert API keys;
in the main panel, create or load a vectorstore and display/clear chat
messages") but never included the actual app code — this is a from-scratch
implementation matching that description and reusing every module built
from the notebook's logic (config, document_loader, embeddings,
vectorstore, retrievers, llm, memory, prompts, chains, rag_pipeline).

Run with:
    streamlit run app.py
"""

import streamlit as st

from chains import create_conversational_retrieval_chain
from config import LOCAL_VECTOR_STORE_DIR, SUPPORTED_LLM_MODELS, TMP_DIR, get_logger
from llm import instantiate_llm
from rag_pipeline import build_retriever

logger = get_logger(__name__)

st.set_page_config(page_title="RAG Chatbot", page_icon="💬", layout="wide")
st.title("💬 RAG Chatbot")
st.caption("Powered by LangChain, Chroma, and your choice of OpenAI / Google / HuggingFace")


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
def init_session_state():
    defaults = {
        "chain": None,
        "memory": None,
        "retriever": None,
        "messages": [],  # list of {"role": "user"/"assistant", "content": str}
        "vectorstore_ready": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ---------------------------------------------------------------------------
# Sidebar: provider, model, parameters, API keys
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. LLM Provider")
    llm_provider = st.selectbox("Provider", options=list(SUPPORTED_LLM_MODELS.keys()))
    model_name = st.selectbox("Model", options=SUPPORTED_LLM_MODELS[llm_provider])

    st.subheader("Parameters")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.5, 0.05)
    top_p = st.slider("Top P", 0.0, 1.0, 0.95, 0.05)

    st.divider()
    st.header("2. API Keys")
    st.caption("Keys are kept only in this browser session — never written to disk.")

    provider_key_labels = {
        "OpenAI": "OpenAI API key",
        "Google": "Google API key",
        "HuggingFace": "HuggingFace API token",
    }
    api_key = st.text_input(provider_key_labels[llm_provider], type="password", key=f"key_{llm_provider}")

    # A retriever built with Contextual_compression or the base similarity
    # search only needs the provider's own key. Cohere reranking needs an
    # additional key, so only ask for it when relevant.
    cohere_api_key = None

    st.divider()
    st.header("3. Retriever")
    retriever_type = st.selectbox(
        "Retriever type",
        options=["Vectorstore_backed_retriever", "Contextual_compression", "Cohere_reranker"],
        help=(
            "Vectorstore_backed_retriever: plain similarity search.\n"
            "Contextual_compression: filters and deduplicates retrieved chunks.\n"
            "Cohere_reranker: reorders results using Cohere's rerank endpoint (needs a Cohere API key)."
        ),
    )
    if retriever_type == "Cohere_reranker":
        cohere_api_key = st.text_input("Cohere API key", type="password", key="key_cohere")

    base_k = st.slider("Documents to retrieve (k)", 1, 20, 10)


# ---------------------------------------------------------------------------
# Main panel: vectorstore creation/loading
# ---------------------------------------------------------------------------
st.header("Knowledge base")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Create a new vectorstore")
    st.caption(f"Upload files, or place them in `{TMP_DIR}` before clicking Build.")
    uploaded_files = st.file_uploader(
        "Upload documents (.txt, .pdf, .csv, .docx)",
        type=["txt", "pdf", "csv", "docx"],
        accept_multiple_files=True,
    )
    new_vectorstore_name = st.text_input("New vectorstore name", value=f"{st.session_state.get('_vs_prefix', 'my_docs')}_{llm_provider}")

    if st.button("Build vectorstore from uploads", disabled=not uploaded_files):
        if not api_key:
            st.error(f"Enter your {provider_key_labels[llm_provider]} in the sidebar first.")
        else:
            TMP_DIR.mkdir(parents=True, exist_ok=True)
            for f in uploaded_files:
                (TMP_DIR / f.name).write_bytes(f.getbuffer())

            with st.spinner("Loading, splitting, and embedding documents — this calls the embeddings API..."):
                try:
                    retriever = build_retriever(
                        create_new_vectorstore=True,
                        llm_service=llm_provider,
                        api_key=api_key,
                        vectorstore_name=new_vectorstore_name,
                        retriever_type=retriever_type,
                        base_retriever_k=base_k,
                        cohere_api_key=cohere_api_key,
                    )
                    st.session_state.retriever = retriever
                    st.session_state.vectorstore_ready = True
                    st.success(f"Vectorstore '{new_vectorstore_name}' created and ready.")
                except Exception as e:
                    logger.exception("Failed to build vectorstore")
                    st.error(f"Failed to build vectorstore: {e}")

with col2:
    st.subheader("Load an existing vectorstore")
    existing = sorted([p.name for p in LOCAL_VECTOR_STORE_DIR.iterdir() if p.is_dir()]) if LOCAL_VECTOR_STORE_DIR.exists() else []

    if existing:
        load_name = st.selectbox("Vectorstore", options=existing)
        if st.button("Load selected vectorstore"):
            if not api_key:
                st.error(f"Enter your {provider_key_labels[llm_provider]} in the sidebar first.")
            else:
                with st.spinner("Loading vectorstore..."):
                    try:
                        retriever = build_retriever(
                            create_new_vectorstore=False,
                            llm_service=llm_provider,
                            api_key=api_key,
                            vectorstore_name=load_name,
                            retriever_type=retriever_type,
                            base_retriever_k=base_k,
                            cohere_api_key=cohere_api_key,
                        )
                        st.session_state.retriever = retriever
                        st.session_state.vectorstore_ready = True
                        st.success(f"Vectorstore '{load_name}' loaded and ready.")
                    except Exception as e:
                        logger.exception("Failed to load vectorstore")
                        st.error(f"Failed to load vectorstore: {e}")
    else:
        st.info("No saved vectorstores found yet. Build one on the left first.")


st.divider()

# ---------------------------------------------------------------------------
# Main panel: chat
# ---------------------------------------------------------------------------
st.header("Chat")

if st.button("Clear chat messages"):
    st.session_state.messages = []
    st.session_state.chain = None
    st.session_state.memory = None
    st.rerun()

if not st.session_state.vectorstore_ready:
    st.info("Create or load a vectorstore above before chatting.")
else:
    # (Re)build the chain if it doesn't exist yet, or the model/provider changed.
    chain_key = (llm_provider, model_name, temperature, top_p)
    if st.session_state.chain is None or st.session_state.get("_chain_key") != chain_key:
        if not api_key:
            st.warning(f"Enter your {provider_key_labels[llm_provider]} in the sidebar to start chatting.")
        else:
            try:
                llm = instantiate_llm(llm_provider, api_key, temperature=temperature, top_p=top_p, model_name=model_name)
                condense_llm = instantiate_llm(llm_provider, api_key, temperature=0.1, top_p=top_p, model_name=model_name)
                chain, memory = create_conversational_retrieval_chain(
                    llm=llm,
                    condense_question_llm=condense_llm,
                    retriever=st.session_state.retriever,
                    model_name=model_name,
                    openai_api_key=api_key if llm_provider == "OpenAI" else None,
                )
                st.session_state.chain = chain
                st.session_state.memory = memory
                st.session_state["_chain_key"] = chain_key
            except Exception as e:
                logger.exception("Failed to build chain")
                st.error(f"Failed to initialize chatbot: {e}")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_question = st.chat_input("Ask a question about your documents...")
    if user_question and st.session_state.chain is not None:
        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.chain.invoke({"question": user_question})
                    answer = response["answer"]
                    answer_text = answer.content if hasattr(answer, "content") else str(answer)
                    st.markdown(answer_text)

                    sources = response.get("source_documents", [])
                    if sources:
                        with st.expander(f"Sources ({len(sources)})"):
                            for i, doc in enumerate(sources):
                                st.markdown(f"**Source {i + 1}**")
                                st.text(doc.page_content[:500])
                                if doc.metadata:
                                    st.caption(str(doc.metadata))
                except Exception as e:
                    logger.exception("Chain invocation failed")
                    answer_text = f"Sorry, something went wrong: {e}"
                    st.error(answer_text)

        st.session_state.messages.append({"role": "assistant", "content": answer_text})
