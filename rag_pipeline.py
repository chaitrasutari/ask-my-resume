"""RAG over a PDF, with memory across turns.

Each follow-up question is first rewritten into a standalone one using the
recent turns, so "what about the second one?" retrieves the right chunks
instead of searching for those words literally. The rewrite and the answer are
two small LCEL chains, which works on LangChain 0.3 and 1.x alike; the old
ConversationalRetrievalChain helper was removed in 1.0.
"""
from __future__ import annotations

import os
from collections import deque
from typing import Deque, List, Tuple

from dotenv import load_dotenv
# FAISS still lives in langchain_community; the PDF is read with pypdf directly
# rather than through the community loader, which is being sunset.
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, LLM_MODEL,
                    MEMORY_TURNS, TOP_K)

load_dotenv()

REWRITE_PROMPT = PromptTemplate.from_template(
    "Given the conversation so far, rewrite the follow-up question so it makes "
    "sense on its own. Keep the original wording where you can, resolve words "
    "like 'it' and 'that one', and reply with the question only.\n\n"
    "Conversation:\n{history}\n\nFollow-up: {question}\n\nStandalone question:"
)

ANSWER_PROMPT = PromptTemplate.from_template(
    "Answer the question using only the document extracts below. If they do not "
    "contain the answer, say so plainly rather than guessing.\n\n"
    "Extracts:\n{context}\n\nQuestion: {question}\n\nAnswer:"
)


def load_chunks(pdf_path: str):
    """Read a PDF and split it into overlapping chunks."""
    from pypdf import PdfReader

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"No PDF at {pdf_path}")
    pages = [
        Document(page_content=page.extract_text() or "",
                 metadata={"source": pdf_path, "page": number})
        for number, page in enumerate(PdfReader(pdf_path).pages)
    ]
    if not any(page.page_content.strip() for page in pages):
        raise ValueError("This PDF has no text layer, so it is probably a scan. "
                         "Run OCR on it first.")
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE,
                                              chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_documents(pages)


def build_llm():
    from langchain_huggingface import HuggingFaceEndpoint

    token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not token:
        raise RuntimeError("HUGGINGFACEHUB_API_TOKEN is not set. Copy .env.example "
                           "to .env and fill it in.")
    return HuggingFaceEndpoint(repo_id=LLM_MODEL, huggingfacehub_api_token=token,
                               temperature=0.3, max_new_tokens=512)


def build_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


class ResumeChat:
    """One conversation over one PDF.

    Holds the index and the recent turns, so each answer can use what came
    before. `llm` and `embeddings` are arguments so tests can pass fakes.
    """

    def __init__(self, pdf_path: str, llm=None, embeddings=None,
                 memory_turns: int = MEMORY_TURNS, top_k: int = TOP_K):
        self.pdf_path = pdf_path
        self.llm = llm or build_llm()
        self.store = FAISS.from_documents(load_chunks(pdf_path),
                                          embeddings or build_embeddings())
        self.retriever = self.store.as_retriever(search_kwargs={"k": top_k})
        self.turns: Deque[Tuple[str, str]] = deque(maxlen=memory_turns)
        self._rewrite = REWRITE_PROMPT | self.llm | StrOutputParser()
        self._answer = ANSWER_PROMPT | self.llm | StrOutputParser()

    @property
    def history(self) -> List[Tuple[str, str]]:
        return list(self.turns)

    def _history_text(self) -> str:
        return "\n".join(f"Q: {q}\nA: {a}" for q, a in self.turns)

    def standalone_question(self, question: str) -> str:
        """Rewrite a follow-up using the thread. The first question is unchanged."""
        if not self.turns:
            return question
        rewritten = self._rewrite.invoke({"history": self._history_text(),
                                          "question": question}).strip()
        return rewritten or question  # an empty rewrite would lose the question

    def ask(self, question: str) -> dict:
        if not question.strip():
            raise ValueError("The question is empty.")
        search_query = self.standalone_question(question)
        documents = self.retriever.invoke(search_query)
        context = "\n\n---\n\n".join(d.page_content for d in documents)
        answer = self._answer.invoke({"context": context, "question": question}).strip()
        self.turns.append((question, answer))
        return {
            "answer": answer,
            "standalone_question": search_query,
            "pages": sorted({d.metadata.get("page", 0) + 1 for d in documents}),
            "sources": [d.page_content for d in documents],
        }

    def reset(self) -> None:
        """Forget the conversation but keep the index."""
        self.turns.clear()


def get_qa_chain(pdf_path: str) -> ResumeChat:
    """Kept so older scripts and notebooks still work."""
    return ResumeChat(pdf_path)
