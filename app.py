"""Ask a question about a folder of documents."""

import argparse
import sys

import requests

from src.answer import NOT_FOUND, answer
from src.index import Index
from src.loader import load_chunks

MIN_SCORE = 0.25


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--docs", default="docs/sample", help="folder of .txt, .md and .pdf files")
    parser.add_argument("--top", type=int, default=3, help="how many passages to use")
    parser.add_argument("--search-only", action="store_true", help="show passages without a language model")
    args = parser.parse_args()

    hits = Index(load_chunks(args.docs)).search(args.question, args.top, MIN_SCORE)
    if not args.search_only:
        try:
            print(answer(args.question, hits))
        except (RuntimeError, requests.RequestException) as error:
            sys.exit(f"Error: {error}")
    elif not hits:
        print(NOT_FOUND)
    if hits:
        print("\nSources:")
    for number, (chunk, score) in enumerate(hits, start=1):
        print(f"[{number}] {chunk.label} (score {score:.2f})")
        if args.search_only:
            print(f"    {' '.join(chunk.text.split())}")


if __name__ == "__main__":
    main()
