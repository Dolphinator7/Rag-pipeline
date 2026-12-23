"""Measure search: is the right document found, and are off-topic questions refused?"""

import json
from pathlib import Path

from app import MIN_SCORE
from src.index import Index
from src.loader import load_chunks


def main():
    cases = json.loads(Path("eval/questions.json").read_text(encoding="utf-8"))
    index = Index(load_chunks("docs/sample"))
    totals = {"first": 0, "top3": 0, "refused": 0}
    for case in cases:
        hits = index.search(case["question"], 3, MIN_SCORE)
        sources = [chunk.source for chunk, _ in hits]
        if case["source"] is None:
            ok = not hits
            totals["refused"] += ok
        else:
            ok = sources[:1] == [case["source"]]
            totals["first"] += ok
            totals["top3"] += case["source"] in sources
        score = f"{hits[0][1]:.2f}" if hits else "none"
        print(f"{'ok  ' if ok else 'MISS'} {score:>5}  {case['question']}  -> {sources[:1]}")
    answerable = sum(case["source"] is not None for case in cases)
    print(f"\nRight document first: {totals['first']}/{answerable}")
    print(f"Right document in top 3: {totals['top3']}/{answerable}")
    print(f"Off-topic questions refused: {totals['refused']}/{len(cases) - answerable}")


if __name__ == "__main__":
    main()
