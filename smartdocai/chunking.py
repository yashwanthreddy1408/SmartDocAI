"""Page-boundary-preserving semantic chunking."""

import re
from collections.abc import Callable
from math import sqrt


MAX_UNIT_CHARS = 360
MAX_CHUNK_CHARS = 900
MIN_CHUNK_CHARS = 260
SIMILARITY_FLOOR = 0.68


def _units(text: str) -> list[str]:
    """Keep paragraph and sentence boundaries before comparing meanings."""
    paragraphs = re.split(r"\n\s*\n", text)
    units: list[str] = []
    for paragraph in paragraphs:
        clean = " ".join(paragraph.split())
        if not clean:
            continue
        sentences = re.split(r"(?<=[.!?])\s+", clean)
        current = ""
        for sentence in sentences:
            words = sentence.split()
            position = 0
            while position < len(words):
                piece_words: list[str] = []
                while position < len(words) and len(" ".join(piece_words + [words[position]])) <= MAX_UNIT_CHARS:
                    piece_words.append(words[position])
                    position += 1
                if not piece_words:
                    piece_words.append(words[position])
                    position += 1
                piece = " ".join(piece_words)
                if current and len(current) + len(piece) + 1 > MAX_UNIT_CHARS:
                    units.append(current)
                    current = piece
                else:
                    current = f"{current} {piece}".strip()
        if current:
            units.append(current)
    return units


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm_left = sqrt(sum(value * value for value in left))
    norm_right = sqrt(sum(value * value for value in right))
    return dot / (norm_left * norm_right)


def semantic_chunks(text: str, embed: Callable[[list[str]], list[list[float]]]) -> list[str]:
    """Group nearby text units when their embeddings are similar, within a size cap."""
    units = _units(text)
    if not units:
        return []
    vectors: list[list[float]] = []
    for start in range(0, len(units), 32):
        vectors.extend(embed(units[start : start + 32]))
    if len(vectors) != len(units):
        raise ValueError("Missing unit embeddings")

    chunks: list[str] = []
    current = units[0]
    for index in range(1, len(units)):
        next_unit = units[index]
        similar = _cosine(vectors[index - 1], vectors[index]) >= SIMILARITY_FLOOR
        fits = len(current) + len(next_unit) + 1 <= MAX_CHUNK_CHARS
        if fits and (similar or len(current) < MIN_CHUNK_CHARS):
            current += " " + next_unit
        else:
            chunks.append(current)
            current = next_unit
    chunks.append(current)
    return chunks
