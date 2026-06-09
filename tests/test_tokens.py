from sciresearch.infra.tokens import chunk_by_tokens, count_tokens


def test_count_tokens_nonzero():
    assert count_tokens("hello world") > 0
    assert count_tokens("") == 0


def test_chunk_by_tokens_overlap_and_coverage():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_by_tokens(text, chunk_tokens=100, overlap=20)
    assert len(chunks) >= 2
    # every chunk is within the size bound (token count, approx via re-encoding)
    for c in chunks:
        assert count_tokens(c) <= 100
    # reconstructed text should contain the first and last words
    joined = " ".join(chunks)
    assert "word0" in joined
    assert "word499" in joined


def test_chunk_empty():
    assert chunk_by_tokens("", 100, 20) == []
