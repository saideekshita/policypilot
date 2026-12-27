"""PolicyPilot: Streamlit chat app for health insurance plan questions."""

import os
from pathlib import Path

import streamlit as st

from rag import (
    DEFAULT_LLM,
    answer_question,
    build_store_from_folder,
    chunk_pages,
    get_client,
    load_embedding_model,
    load_pdf,
)

DOCS_DIR = Path(__file__).parent / "docs"

EXAMPLE_QUESTIONS = [
    "What is the in-network deductible?",
    "How much do I pay for a specialist visit?",
    "What is the out-of-pocket limit?",
    "How much does an emergency room visit cost?",
    "Should I take ibuprofen for back pain?",
]

st.set_page_config(page_title="PolicyPilot", page_icon="🩺", layout="wide")


def get_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY", "")
def get_llm_name():
    """Model ID can be changed in secrets.toml without editing code."""
    try:
        return st.secrets.get("GROQ_MODEL", DEFAULT_LLM)
    except Exception:
        return os.getenv("GROQ_MODEL", DEFAULT_LLM)

@st.cache_resource(show_spinner="Loading embedding model...")
def get_model():
    return load_embedding_model()


@st.cache_resource(show_spinner="Indexing plan documents...")
def get_default_store():
    return build_store_from_folder(get_model(), DOCS_DIR)


def get_store():
    """Use the bundled plans, plus any plans the user uploaded this session."""
    if "store" not in st.session_state:
        st.session_state.store = get_default_store()
    return st.session_state.store


# ---------- Sidebar ----------
with st.sidebar:
    st.title("🩺 PolicyPilot")
    st.caption("Ask questions about health insurance plans. Answers cite the plan and page.")

    store = get_store()
    st.subheader("Indexed plans")
    if store.sources:
        for name in store.sources:
            st.markdown(f"- {name}")
    else:
        st.warning("No plans indexed yet. Add PDFs to the docs folder or upload one below.")

    uploaded = st.file_uploader("Add a plan (Summary of Benefits and Coverage PDF)", type="pdf", accept_multiple_files=True)
    if uploaded and st.button("Index uploaded plans"):
        with st.spinner("Indexing..."):
            from rag import VectorStore

            # Copy the bundled store so uploads stay private to this session.
            new_store = VectorStore(get_model())
            new_store.add(store.chunks)
            for f in uploaded:
                new_store.add(chunk_pages(load_pdf(f), f.name))
            st.session_state.store = new_store
        st.rerun()

    st.subheader("Settings")
    top_k = st.slider("Chunks to retrieve", 2, 10, 5)
    show_sources = st.checkbox("Show sources", value=True)

    st.subheader("Try asking")
    for q in EXAMPLE_QUESTIONS:
        if st.button(q, use_container_width=True):
            st.session_state.pending_question = q

    st.divider()
    st.caption(
        "For information only. Not medical advice and not an official statement of benefits. "
        "Always confirm with your insurer."
    )

# ---------- Main chat ----------
st.header("Ask about your health plan")

api_key = get_api_key()
if not api_key:
    st.error("Missing GROQ_API_KEY. Add it to .streamlit/secrets.toml locally, or to Secrets on Streamlit Cloud.")
    st.stop()

client = get_client(api_key)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])

question = st.chat_input("e.g. How much do I pay for an MRI?")
if not question:
    question = st.session_state.pop("pending_question", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching your plans..."):
            try:
                result = answer_question(client, get_store(), question, k=top_k, model=get_llm_name())
            except Exception as e:  # network or API errors
                result = {"answer": f"Something went wrong calling the model: {e}", "sources": [],
                          "retrieval_ms": 0.0, "generation_ms": 0.0, "guardrail": "error"}

        st.markdown(result["answer"])
        total_ms = result["retrieval_ms"] + result["generation_ms"]
        meta = f"⏱️ {total_ms:.0f} ms (retrieval {result['retrieval_ms']:.0f} ms, generation {result['generation_ms']:.0f} ms)"
        if result["guardrail"] in ("medical_advice", "low_similarity"):
            meta += f" · 🛡️ guardrail: {result['guardrail'].replace('_', ' ')}"
        st.caption(meta)

        if show_sources and result["sources"]:
            with st.expander("Sources"):
                for n, (chunk, score) in enumerate(result["sources"], start=1):
                    st.markdown(f"**[{n}] {chunk.source}, page {chunk.page}** · similarity {score:.2f}")
                    st.caption(chunk.text[:400] + ("..." if len(chunk.text) > 400 else ""))

    st.session_state.messages.append({"role": "assistant", "content": result["answer"], "meta": meta})
