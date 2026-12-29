"""Command-line chat over a resume PDF."""
import argparse
import sys

from config import PDF_PATH
from rag_pipeline import ResumeChat


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", nargs="?", default=PDF_PATH, help="path to the PDF")
    args = parser.parse_args()

    try:
        chat = ResumeChat(args.pdf)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Could not start: {exc}", file=sys.stderr)
        return 1

    print(f"Reading {args.pdf}. Ask a question, 'reset' to forget the thread, "
          f"or 'exit' to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"exit", "quit"}:
            return 0
        if question.lower() == "reset":
            chat.reset()
            print("Thread cleared.")
            continue
        if not question:
            continue
        try:
            result = chat.ask(question)
        except Exception as exc:
            print(f"That question failed: {exc}", file=sys.stderr)
            continue
        print(f"\n{result['answer']}")
        if result["pages"]:
            print(f"(pages {', '.join(str(p) for p in result['pages'])})")


if __name__ == "__main__":
    raise SystemExit(main())
