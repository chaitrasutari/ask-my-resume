"""Tests with a fake LLM and fake embeddings, so they need no network."""
import io

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake import FakeListLLM

import rag_pipeline
from rag_pipeline import ResumeChat, load_chunks

RESUME = (
    "Chaitra Sutari is an AI engineer. "
    "She built SmartDoc AI, a document question answering service on AWS. "
    "She also built VisionIQ, a real time object detection dashboard. "
    "Her strongest languages are Python and SQL."
)


@pytest.fixture
def pdf(tmp_path):
    """A small real PDF with a text layer."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    lines = [RESUME[i:i + 70] for i in range(0, len(RESUME), 70)]
    body = "BT /F1 11 Tf 40 740 Td 14 TL\n" + "".join(
        f"({line}) Tj T*\n" for line in lines) + "ET"
    stream = DecodedStreamObject()
    stream.set_data(body.encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    font = DictionaryObject()
    font.update({NameObject("/Type"): NameObject("/Font"),
                 NameObject("/Subtype"): NameObject("/Type1"),
                 NameObject("/BaseFont"): NameObject("/Helvetica")})
    fonts = DictionaryObject()
    fonts[NameObject("/F1")] = writer._add_object(font)
    resources = DictionaryObject()
    resources[NameObject("/Font")] = fonts
    page[NameObject("/Resources")] = resources
    path = tmp_path / "resume.pdf"
    buffer = io.BytesIO()
    writer.write(buffer)
    path.write_bytes(buffer.getvalue())
    return str(path)


def chat_with(pdf_path, replies, **kwargs):
    return ResumeChat(pdf_path, llm=FakeListLLM(responses=replies),
                      embeddings=DeterministicFakeEmbedding(size=64), **kwargs)


def test_load_chunks_reads_the_pdf(pdf):
    chunks = load_chunks(pdf)
    assert chunks and "AI engineer" in " ".join(c.page_content for c in chunks)


def test_missing_pdf_is_reported_clearly(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_chunks(str(tmp_path / "nope.pdf"))


def test_a_pdf_without_text_is_reported_as_a_scan(tmp_path):
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    path = tmp_path / "scan.pdf"
    with open(path, "wb") as fh:
        writer.write(fh)
    with pytest.raises(ValueError, match="scan"):
        load_chunks(str(path))


def test_the_first_question_is_not_rewritten(pdf):
    chat = chat_with(pdf, ["Python and SQL."])
    result = chat.ask("What are her strongest languages?")
    assert result["standalone_question"] == "What are her strongest languages?"
    assert result["answer"] == "Python and SQL."
    assert result["pages"] == [1]


def test_a_follow_up_is_rewritten_using_the_thread(pdf):
    # First answer, then the rewrite of the follow-up, then its answer.
    chat = chat_with(pdf, ["SmartDoc AI and VisionIQ.",
                           "What does VisionIQ do?",
                           "It is a real time object detection dashboard."])
    chat.ask("What did she build?")
    result = chat.ask("What about the second one?")
    assert result["standalone_question"] == "What does VisionIQ do?"
    assert "detection" in result["answer"]


def test_an_empty_rewrite_keeps_the_original_question(pdf):
    chat = chat_with(pdf, ["First answer.", "   ", "Second answer."])
    chat.ask("What did she build?")
    assert chat.ask("And the other?")["standalone_question"] == "And the other?"


def test_memory_keeps_only_the_recent_turns(pdf):
    chat = chat_with(pdf, ["a"] * 12, memory_turns=2)
    for i in range(4):
        chat.ask(f"question {i}")
    assert [q for q, _ in chat.history] == ["question 2", "question 3"]


def test_reset_clears_the_thread_but_keeps_the_index(pdf):
    chat = chat_with(pdf, ["one", "two", "three"])
    chat.ask("What did she build?")
    chat.reset()
    assert chat.history == []
    assert chat.ask("What languages?")["standalone_question"] == "What languages?"


def test_an_empty_question_is_rejected(pdf):
    with pytest.raises(ValueError):
        chat_with(pdf, ["x"]).ask("   ")


def test_retrieval_is_capped_at_top_k(pdf):
    chat = chat_with(pdf, ["answer"], top_k=1)
    assert len(chat.ask("What did she build?")["sources"]) == 1


def test_build_llm_explains_a_missing_token(monkeypatch):
    monkeypatch.delenv("HUGGINGFACEHUB_API_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="HUGGINGFACEHUB_API_TOKEN"):
        rag_pipeline.build_llm()
