"""Text chunking helpers for Ollama map-reduce pipelines."""


def word_chunks(text: str, words_per_chunk: int, *, max_chunks: int | None = None) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    for i in range(0, len(words), words_per_chunk):
        chunks.append(" ".join(words[i : i + words_per_chunk]))
        if max_chunks and len(chunks) >= max_chunks:
            break
    return chunks
