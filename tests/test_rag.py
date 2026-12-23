import numpy as np
import pytest

from src.answer import NOT_FOUND, answer
from src.index import Index
from src.loader import Chunk, load_chunks, split_text

WORDS = ["leave", "laptop", "flight"]


def fake_embed(texts):
    """One dimension per known word, so tests need no model download."""
    return np.array([[t.lower().count(w) for w in WORDS] + [0.01] for t in texts], dtype="float32")


@pytest.fixture
def index():
    chunks = [Chunk("Leave is 24 days", "leave.md"), Chunk("Report a lost laptop", "security.md")]
    return Index(chunks, fake_embed)


def test_split_keeps_every_word_and_the_size_limit():
    text = "one two three four five. " * 60 + "\n\nlast paragraph"
    chunks = split_text(text, 100)
    assert max(map(len, chunks)) <= 100
    assert " ".join(chunks).split() == text.split()


def test_split_handles_a_word_longer_than_the_limit():
    assert "".join(split_text("x" * 250, 100)) == "x" * 250


def test_loader_records_the_source(tmp_path):
    (tmp_path / "a.md").write_text("hello", encoding="utf-8")
    assert load_chunks(tmp_path) == [Chunk("hello", "a.md")]


def test_empty_folder_is_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="No readable"):
        load_chunks(tmp_path)


def test_search_finds_the_right_document(index):
    assert index.search("lost my laptop", k=1)[0][0].source == "security.md"


def test_search_can_ask_for_more_than_there_is(index):
    assert len(index.search("leave", k=50)) == 2


def test_weak_matches_are_dropped(index):
    assert index.search("flight", min_score=0.3) == []


def test_no_hits_never_calls_the_model():
    def llm(prompt):
        raise AssertionError("model was called")

    assert answer("anything", [], llm) == NOT_FOUND


def test_prompt_numbers_the_sources(index):
    prompt = answer("leave?", index.search("leave", k=1), llm=lambda p: p)
    assert "[1] Leave is 24 days" in prompt
    assert "Question: leave?" in prompt
