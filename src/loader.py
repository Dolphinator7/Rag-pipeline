"""Read documents and split them into chunks that remember where they came from."""

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

TEXT_TYPES = {".txt", ".md"}


@dataclass
class Chunk:
    text: str
    source: str
    page: int | None = None

    @property
    def label(self) -> str:
        return f"{self.source}, page {self.page}" if self.page else self.source


def split_text(text: str, size: int = 200) -> list[str]:
    """Join paragraphs until a chunk is full. Long paragraphs are split between words."""
    pieces = []
    for paragraph in (" ".join(p.split()) for p in text.split("\n\n")):
        while len(paragraph) > size:
            cut = paragraph.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            pieces.append(paragraph[:cut])
            paragraph = paragraph[cut:].strip()
        if paragraph:
            pieces.append(paragraph)

    chunks = []
    for piece in pieces:
        if chunks and len(chunks[-1]) + len(piece) + 1 <= size:
            chunks[-1] += "\n" + piece
        else:
            chunks.append(piece)
    return chunks


def load_chunks(folder: str | Path, size: int = 200) -> list[Chunk]:
    folder = Path(folder)
    chunks = []
    for path in sorted(folder.rglob("*")):
        source = path.relative_to(folder).as_posix()
        if path.suffix.lower() in TEXT_TYPES:
            chunks += [Chunk(t, source) for t in split_text(path.read_text(encoding="utf-8"), size)]
        elif path.suffix.lower() == ".pdf":
            for number, page in enumerate(PdfReader(path).pages, start=1):
                chunks += [Chunk(t, source, number) for t in split_text(page.extract_text() or "", size)]
    if not chunks:
        raise ValueError(f"No readable .txt, .md or .pdf files in {folder}")
    return chunks
