"""Streamlit chat over a resume PDF, with the thread kept across turns."""
import tempfile
from pathlib import Path

import streamlit as st

from rag_pipeline import ResumeChat

st.set_page_config(page_title="Ask My Resume", page_icon="📄", layout="centered")
st.title("Ask My Resume")
st.caption("Upload a PDF and ask about it. Follow-up questions keep the thread.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def start_chat(path: str) -> None:
    with st.spinner("Reading and indexing the document…"):
        st.session_state.chat = ResumeChat(path)
    st.session_state.messages = []


uploaded = st.file_uploader("PDF", type="pdf")
if uploaded and st.session_state.get("uploaded_name") != uploaded.name:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded.getbuffer())
        path = tmp.name
    st.session_state.uploaded_name = uploaded.name
    try:
        start_chat(path)
    except (ValueError, RuntimeError) as exc:
        st.error(str(exc))
        st.stop()
    finally:
        Path(path).unlink(missing_ok=True)  # indexed in memory, no need to keep it

if "chat" not in st.session_state:
    st.info("Upload a PDF to begin.")
    st.stop()

if st.button("Clear the thread"):
    st.session_state.chat.reset()
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("pages"):
            st.caption(f"Pages {', '.join(str(p) for p in message['pages'])}")

question = st.chat_input("Ask about this document")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking…"):
                result = st.session_state.chat.ask(question)
        except Exception as exc:
            st.error(f"That question failed: {exc}")
        else:
            st.markdown(result["answer"])
            if result["pages"]:
                st.caption(f"Pages {', '.join(str(p) for p in result['pages'])}")
            with st.expander("Retrieved text"):
                for source in result["sources"]:
                    st.text(source[:600])
            st.session_state.messages.append({"role": "assistant",
                                             "content": result["answer"],
                                             "pages": result["pages"]})
