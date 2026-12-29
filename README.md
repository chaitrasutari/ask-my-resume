# Ask My Resume

Ask questions about a PDF and get answers with the page they came from.
Follow-up questions work, because the thread is carried into retrieval.

Live app: https://chaitrasutari-askmyresume.streamlit.app/

## How the memory works

A retriever alone cannot handle "what about the second one?" — those words
match nothing in the document. So each turn runs twice through the model:

1. **Rewrite.** The recent turns plus the new question produce a standalone
   question. "What about the second one?" becomes "What does VisionIQ do?"
2. **Retrieve and answer.** The standalone question fetches chunks from FAISS,
   and the answer is generated from those chunks only.

The last `MEMORY_TURNS` turns are kept, five by default, so a long chat cannot
grow the prompt without limit. The first question is never rewritten, since
there is nothing to resolve it against.

```
question ──> rewrite with history ──> FAISS search ──> answer from extracts
                                                           │
                                                   stored as a turn
```

Both steps are small LCEL chains, `prompt | llm | parser`. The older
`ConversationalRetrievalChain` helper did the same thing, but it was removed in
LangChain 1.0.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env            # add your Hugging Face token
streamlit run streamlit_app.py  # or: python app.py path/to/file.pdf
```

In the terminal app, `reset` clears the thread and `exit` quits.

## Settings

Every value in `config.py` can be overridden with an environment variable:
`RESUME_PDF_PATH`, `EMBEDDING_MODEL`, `LLM_MODEL`, `CHUNK_SIZE`,
`CHUNK_OVERLAP`, `TOP_K`, `MEMORY_TURNS`.

| Part | Default |
|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Model | `HuggingFaceH4/zephyr-7b-beta`, through the Hugging Face Inference API |
| Index | FAISS, in memory |
| Chunks | 800 characters, 120 overlapping |

## Test

```bash
pytest
```

11 tests, using a fake model and fake embeddings so nothing is downloaded. They
cover the rewrite, the memory window, `reset`, the top-k cap, and the errors for
a missing PDF, a scanned PDF and a missing token.

## Notes and limits

- The index is rebuilt on every upload and lives in memory, which suits one
  document at a time but not a large library.
- A scanned PDF has no text layer and is rejected with an explanation. Running
  OCR first would fix it.
- Answers come only from retrieved extracts, so a fact spread across distant
  pages can be missed.
- Each turn makes two model calls, so a follow-up costs roughly twice a first
  question.
