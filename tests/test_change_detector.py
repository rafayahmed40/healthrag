"""Unit tests for the incremental change detector logic."""
import pytest
from ingest.chunker import chunk_document


def test_same_content_produces_same_hashes():
    chunks1 = chunk_document("pmid1", "Title", "Abstract text about diabetes.")
    chunks2 = chunk_document("pmid1", "Title", "Abstract text about diabetes.")
    hashes1 = {c["chunk_idx"]: c["chunk_hash"] for c in chunks1}
    hashes2 = {c["chunk_idx"]: c["chunk_hash"] for c in chunks2}
    assert hashes1 == hashes2


def test_title_edit_changes_first_chunk_hash():
    original = chunk_document("p1", "Original Title", "Same abstract. " * 30)
    modified = chunk_document("p1", "Modified Title", "Same abstract. " * 30)

    orig_hashes = {c["chunk_idx"]: c["chunk_hash"] for c in original}
    mod_hashes = {c["chunk_idx"]: c["chunk_hash"] for c in modified}

    # Chunk 0 contains the title — must differ
    assert orig_hashes[0] != mod_hashes[0]


def test_abstract_paragraph_edit_changes_only_some_chunks():
    """Editing one paragraph mid-abstract should change a subset of chunks."""
    word_block = "word " * 50
    # Build an abstract with distinct sections
    abstract = f"{word_block} SECTION_A {word_block} SECTION_B {word_block}"
    abstract_modified = abstract.replace("SECTION_A", "CHANGED")

    orig_chunks = chunk_document("p2", "Title", abstract)
    mod_chunks = chunk_document("p2", "Title", abstract_modified)

    orig_hashes = {c["chunk_idx"]: c["chunk_hash"] for c in orig_chunks}
    mod_hashes = {c["chunk_idx"]: c["chunk_hash"] for c in mod_chunks}

    changed = sum(1 for k in orig_hashes if orig_hashes.get(k) != mod_hashes.get(k))
    total = len(orig_hashes)

    # At least one chunk should change, but not all (for large docs)
    assert changed >= 1
    if total > 1:
        # This is the key metric: incremental is cheaper than full reindex
        assert changed < total


def test_change_ratio_small_edit():
    """A title-only edit should change <50% of chunks on a multi-chunk doc."""
    long_abstract = "The patient received standard care. " * 40
    orig = chunk_document("p3", "Original Title Here", long_abstract)
    mod = chunk_document("p3", "Modified Title Only", long_abstract)

    if len(orig) < 2:
        pytest.skip("Doc too short to measure ratio meaningfully")

    orig_hashes = {c["chunk_idx"]: c["chunk_hash"] for c in orig}
    mod_hashes = {c["chunk_idx"]: c["chunk_hash"] for c in mod}

    changed = sum(1 for k in orig_hashes if orig_hashes.get(k) != mod_hashes.get(k))
    ratio = changed / len(orig)
    assert ratio < 0.5, f"Expected <50% chunks changed for title-only edit, got {ratio:.2f}"
