"""Unit tests for the token-aware chunker."""
import pytest
from ingest.chunker import chunk_text, chunk_hash, chunk_document, CHUNK_SIZE, CHUNK_OVERLAP


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []


def test_short_text_yields_single_chunk():
    text = "This is a short medical abstract about diabetes treatment."
    chunks = chunk_text(text)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_size_respected():
    """Generate text well over CHUNK_SIZE tokens and verify chunk token counts."""
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    # ~600 token text
    word = "metformin "
    long_text = word * 80
    chunks = chunk_text(long_text, encoder=enc)
    assert len(chunks) >= 2
    for chunk in chunks[:-1]:
        token_count = len(enc.encode(chunk))
        assert token_count <= CHUNK_SIZE


def test_overlap_preserved():
    """Last CHUNK_OVERLAP tokens of chunk N appear in chunk N+1."""
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    long_text = "word " * 200
    chunks = chunk_text(long_text, encoder=enc)
    if len(chunks) < 2:
        pytest.skip("Not enough chunks to test overlap")

    tokens_0 = enc.encode(chunks[0])
    tokens_1 = enc.encode(chunks[1])
    overlap_from_0 = tokens_0[-CHUNK_OVERLAP:]
    start_of_1 = tokens_1[: CHUNK_OVERLAP]
    assert overlap_from_0 == start_of_1


def test_chunk_hash_is_deterministic():
    text = "The quick brown fox jumps over the lazy dog."
    assert chunk_hash(text) == chunk_hash(text)


def test_chunk_hash_differs_for_different_text():
    assert chunk_hash("text A") != chunk_hash("text B")


def test_chunk_hash_is_64_hex_chars():
    h = chunk_hash("sample text")
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


def test_chunk_document_returns_dicts():
    pmid = "12345678"
    title = "Metformin therapy in type 2 diabetes"
    abstract = "We conducted a randomized controlled trial. " * 20
    chunks = chunk_document(pmid, title, abstract)
    assert len(chunks) >= 1
    for i, c in enumerate(chunks):
        assert c["pmid"] == pmid
        assert c["chunk_idx"] == i
        assert isinstance(c["chunk_text"], str)
        assert len(c["chunk_hash"]) == 64


def test_chunk_document_empty_abstract():
    chunks = chunk_document("99999", "Title only", "")
    assert len(chunks) >= 1


def test_chunk_document_idx_sequential():
    title = "Study"
    abstract = "word " * 300
    chunks = chunk_document("111", title, abstract)
    indices = [c["chunk_idx"] for c in chunks]
    assert indices == list(range(len(chunks)))
