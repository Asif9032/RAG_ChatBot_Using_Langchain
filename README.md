# RAG Chatbot — Deployment Package

A production-structured version of the RAG chatbot notebook: multi-provider
(OpenAI / Google / HuggingFace) retrieval-augmented generation over your
own documents, with Chroma as the vector store and a working Streamlit UI.

## What changed from the notebook

| Issue in the notebook | Fix in this package |
|---|---|
| `create_vectorstore()` (cell 34) returned `new_vectorstore_name`, a variable never defined anywhere — calling it raised `NameError` | `vectorstore.py::create_vectorstore()` returns `(vector_store, vectorstore_name)` using the name actually passed in |
| `retrieval_blocks()` (cell 58) assigned the buggy tuple return directly to `vector_store`, so downstream `vector_store._collection` calls would fail | `rag_pipeline.py::build_retriever()` correctly unpacks `vector_store, _ = create_vectorstore(...)` |
| Bare `except Exception as e: print(e)` swallowed all errors silently, including the two bugs above | Errors are logged with full context and re-raised, or surfaced as a clear Streamlit error box |
| `answer_template()` defined twice, identically (cells 76 and 105) | Defined once in `prompts.py`, imported everywhere |
| API keys fetched via `getpass()` mid-notebook — fine interactively, breaks in a deployed app (blocks on stdin with nothing to prompt) | `.env` file support via `python-dotenv`, plus a sidebar input in the app |
| No way to build a vectorstore outside notebook cells | `ingest.py` — a standalone CLI |
| "We built a Streamlit application" — only a screenshot was included, no code | `app.py` — a full working implementation matching the screenshot's described UI |
| Silent `if/if/if` fallthroughs left variables undefined for unrecognized providers | Explicit `ValueError` with a clear message in `embeddings.py`, `llm.py`, `rag_pipeline.py` |

## What I could and couldn't test here

My sandbox can reach PyPI (for `pip install`) but **not** `api.openai.com`,
`generativelanguage.googleapis.com`, `huggingface.co`, or `api.cohere.ai`.
So, verified end-to-end in this environment:
- Every module imports cleanly with the real installed dependencies.
- Document loading and text splitting on real `.txt` files.
- The full Chroma vectorstore lifecycle (create → persist → reload →
  similarity search) using a deterministic fake embeddings class, which
  specifically proves the tuple-unpacking bug fix works correctly end to
  end — the original notebook code would have raised `NameError` before
  ever reaching this point.
- Error handling for unrecognized providers and missing keys.
- The Streamlit app boots cleanly (HTTP 200, no exceptions) with the real
  dependencies installed.

**Not verified here** (needs your real API keys and network access): an
actual embedding call to OpenAI/Google/HuggingFace, an actual chat
completion, and Cohere reranking. The code paths are direct, tested-logic
ports of your notebook's working cells, so they should behave the same —
but you should run one real end-to-end chat exchange yourself before
trusting this in front of users.

## File overview

```
config.py           - paths, .env loading, logging, supported models list
document_loader.py   - load_documents(), split_documents()
embeddings.py        - select_embeddings_model() for OpenAI/Google/HuggingFace
vectorstore.py        - create_vectorstore(), load_vectorstore()  [bug fixed]
retrievers.py         - vectorstore_backed_retriever, compression_retriever, cohere_rerank_retriever
llm.py                - instantiate_llm() for the three providers
memory.py             - create_memory() (summary-buffer for gpt-3.5-turbo, buffer otherwise)
prompts.py            - standalone_question_prompt, answer_template()  [deduplicated]
chains.py             - create_conversational_retrieval_chain() (built-in) and
                        custom_conversational_retrieval_chain() (step-by-step LCEL)
rag_pipeline.py        - build_retriever(): ties loader+embeddings+vectorstore+retriever together
ingest.py              - CLI: build a vectorstore from a folder of documents
app.py                 - the Streamlit chatbot UI
requirements.txt      - pinned dependencies
.env.example          - template for your API keys
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and fill in the API key(s) for whichever provider(s) you'll use
```

## Option A: ingest documents from the command line, then chat in the app

```bash
python ingest.py --docs ./my_documents --provider OpenAI --name my_docs_openai
streamlit run app.py
```
In the app, under "Load an existing vectorstore," select `my_docs_openai`
and click Load.

## Option B: do everything in the app

```bash
streamlit run app.py
```
Enter your API key in the sidebar, upload files under "Create a new
vectorstore," name it, and click Build. Once ready, use the chat box below.

## Choosing a retriever type

- **Vectorstore_backed_retriever** — plain similarity (or MMR) search.
  Fastest, simplest, a good default.
- **Contextual_compression** — splits, deduplicates, and filters retrieved
  chunks before they reach the LLM. Costs an extra embeddings call per
  query, but reduces irrelevant context and token usage on the answer call.
- **Cohere_reranker** — reorders retrieved documents using Cohere's rerank
  endpoint. Needs a separate Cohere API key. Often the highest-quality
  option if you have that key available.

## Notes / known limitations (carried over from the notebook, or introduced by productionizing)

- `ConversationSummaryBufferMemory` (used automatically when
  `model_name == "gpt-3.5-turbo"`) requires an OpenAI key even if your
  main chat model is Google or HuggingFace, since summarizing older turns
  is itself an LLM call. If you're not using OpenAI at all, pick any other
  model name to get the simpler `ConversationBufferMemory` instead.
- The HuggingFace path uses `HuggingFaceHub`, which depends on the model
  you choose being available via HuggingFace's hosted Inference API —
  not every model on the Hub supports this.
- Chat history in the Streamlit app lives in `st.session_state`, so it
  resets if the browser tab is closed or the server restarts — there's no
  persistent chat storage across sessions in this version.
- As in the notebook, documents are embedded and stored per-provider (a
  vectorstore built with OpenAI embeddings can't be queried with Google
  embeddings) — the vectorstore name convention in `app.py` includes the
  provider for this reason.
