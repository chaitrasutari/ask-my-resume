---
title: Ask My Resume
emoji: 📄
colorFrom: indigo
colorTo: blue
sdk: streamlit
app_file: streamlit_app.py
pinned: false
license: mit
---

# Ask My Resume

Upload a PDF and ask about it. Follow-up questions work, because each one is
rewritten into a standalone question from the conversation so far before
anything is retrieved, and every answer cites the page it came from.

Built with LangChain and FAISS, with embeddings from `all-MiniLM-L6-v2`.

Source: https://github.com/chaitrasutari/ask-my-resume
