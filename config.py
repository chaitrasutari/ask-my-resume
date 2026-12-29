"""Settings. Every value can be overridden with an environment variable."""
import os

# The sample PDF next to this file, so the project runs after a clone.
PDF_PATH = os.getenv("RESUME_PDF_PATH", "sample_resume.pdf")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_MODEL = os.getenv("LLM_MODEL", "HuggingFaceH4/zephyr-7b-beta")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 120))
TOP_K = int(os.getenv("TOP_K", 4))

# How many previous turns the chain may use when rewriting a follow-up question.
MEMORY_TURNS = int(os.getenv("MEMORY_TURNS", 5))
