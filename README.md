# RAG pipeline

Ask a question about your own documents and get an answer that lists its sources. If nothing in the documents matches, it says so and never calls the language model.

```
.txt / .md / .pdf -> small passages -> embeddings -> FAISS search -> language model -> answer + sources
```

## Try it

```bash
pip install -r requirements.txt
python app.py "I lost my phone, who do I tell?" --search-only
```

`--search-only` shows the passages it found and needs no API key. The first run downloads a small embedding model.

For written answers, get a [Groq](https://console.groq.com) API key and run:

```bash
export GROQ_API_KEY=your_key
python app.py "How long can new parents take off?"
```

Use your own files with `--docs path/to/folder`.

## Does the search work?

`python -m eval.run` asks 16 questions about the four sample policies. Twelve have an answer, usually worded differently from the document. Four are off-topic.

| Check | Passages up to 600 characters | Up to 200 characters |
| --- | --- | --- |
| Right document first | 8 of 12 | 12 of 12 |
| Off-topic questions refused | 4 of 4 | 4 of 4 |

Long passages mixed several topics, which weakened the match. The 600-character run used a minimum score of 0.30, and the 200-character run uses 0.25.

This is a small test, and I chose the settings using the same questions, so expect lower scores on new documents. It measures search only, not the written answers.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests use a stand-in for the embedding model, so they need no download or API key.

## Project structure

```
app.py            Command line
src/loader.py     Read files and split them into passages
src/index.py      Embeddings and FAISS search
src/answer.py     Prompt and language model call
eval/             Search evaluation
docs/sample/      Made-up company policies
```

## Limits

- The index is rebuilt on every run, which is fine for small folders only
- Scanned PDFs have no text to read, so they are skipped
