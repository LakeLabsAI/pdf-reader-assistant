"""Streamlit user interface for PDF Reader Assistant."""

from __future__ import annotations

import hashlib
import os

import streamlit as st

from rag import DocumentIndex, answer_question, extract_pdf


st.set_page_config(
    page_title="PDF Reader Assistant",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #f6f8fb; }
    .block-container { max-width: 880px; padding-top: 2.3rem; }
    .hero {
        padding: 1.6rem 1.8rem;
        border-radius: 18px;
        color: white;
        background: linear-gradient(135deg, #17365d 0%, #2e74b5 100%);
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 30px rgba(23, 54, 93, 0.16);
    }
    .hero h1 { margin: 0 0 .35rem 0; font-size: 2.2rem; }
    .hero p { margin: 0; opacity: .9; font-size: 1.02rem; }
    .status-card {
        border: 1px solid #dce5ef;
        background: white;
        color: #1f2933;
        border-radius: 12px;
        padding: .8rem 1rem;
        margin: .6rem 0 1rem 0;
    }
    [data-testid="stChatMessage"] {
        background: white;
        border: 1px solid #e1e7ef;
        border-radius: 14px;
        padding: .35rem .75rem;
    }
    </style>
    <div class="hero">
      <h1>PDF Reader Assistant</h1>
      <p>Upload a PDF, ask questions, and get grounded answers with page references.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input(
        "OpenAI API key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="Used only for the current session and sent directly to the OpenAI API.",
    )
    model = st.text_input(
        "Model",
        value=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        help="Change this if your OpenAI project uses a different text model.",
    )
    st.caption("Uploaded files are processed in memory and are not saved by the app.")

uploaded = st.file_uploader("Choose a text-based PDF", type=["pdf"])

if "messages" not in st.session_state:
    st.session_state.messages = []

if uploaded is None:
    st.info("Upload a PDF to begin. Scanned image-only PDFs require OCR and are not supported in this prototype.")
    st.stop()

file_bytes = uploaded.getvalue()
file_hash = hashlib.sha256(file_bytes).hexdigest()

if st.session_state.get("file_hash") != file_hash:
    try:
        with st.spinner("Reading and indexing the document..."):
            chunks, page_count = extract_pdf(file_bytes)
            index = DocumentIndex(chunks)
        st.session_state.file_hash = file_hash
        st.session_state.index = index
        st.session_state.page_count = page_count
        st.session_state.chunk_count = len(chunks)
        st.session_state.messages = []
    except Exception as exc:
        st.error(f"The PDF could not be processed: {exc}")
        st.stop()

st.markdown(
    f"<div class='status-card'><strong>{uploaded.name}</strong><br>"
    f"{st.session_state.page_count} pages · {st.session_state.chunk_count} searchable sections</div>",
    unsafe_allow_html=True,
)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about this PDF")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    results = st.session_state.index.search(question, top_k=4)
    with st.chat_message("assistant"):
        if not results:
            answer = "I could not find relevant information in this document. Try using different keywords."
            st.markdown(answer)
        elif api_key:
            try:
                with st.spinner("Finding the answer..."):
                    answer = answer_question(question, results, api_key, model)
                st.markdown(answer)
            except Exception as exc:
                answer = f"The AI response could not be generated: {exc}"
                st.error(answer)
        else:
            answer = (
                "Add an OpenAI API key in the sidebar to generate a grounded answer. "
                "The most relevant source excerpts are shown below."
            )
            st.warning(answer)

        if results:
            with st.expander("Sources used"):
                for result in results:
                    st.markdown(f"**Page {result.chunk.page} · relevance {result.score:.0%}**")
                    st.write(result.chunk.text)

    st.session_state.messages.append({"role": "assistant", "content": answer})

