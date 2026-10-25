"""Checks for page-local semantic grouping."""

from smartdocai.chunking import semantic_chunks


def fake_embed(texts: list[str]) -> list[list[float]]:
    return [[1.0, 0.0] if "inspection" in text.lower() else [0.0, 1.0] for text in texts]


def test_topic_change_starts_a_new_chunk() -> None:
    inspection = "Inspection checks the actuator housing and mounting bolts. " * 6
    fuel = "Fuel pressure must be recorded before the engine test. " * 6
    chunks = semantic_chunks(inspection + "\n\n" + fuel, fake_embed)

    assert len(chunks) == 2
    assert "actuator" in chunks[0]
    assert "Fuel pressure" in chunks[1]


def test_empty_page_yields_no_chunks() -> None:
    assert semantic_chunks("  \n\n  ", fake_embed) == []
