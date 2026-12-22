import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hypothesis import assume, given
from hypothesis import strategies as st

from rag.ingest import chunk_text

strategies = {
    "text": st.text(alphabet="ab .\n", max_size=80),
    "size": st.integers(1, 40),
    "overlap": st.integers(0, 39),
}


def check(text, size, overlap):
    assume(overlap < size)
    chunks = chunk_text(text, size, overlap)
    core = text.strip()
    nonblank = [c.strip() for c in chunks if c.strip()]
    if not core:
        assert not nonblank, (text, size, overlap, chunks)
        return
    assert nonblank, (text, size, overlap, chunks)
    assert core.startswith(nonblank[0]), (text, size, overlap, chunks)
    assert core.endswith(nonblank[-1]), (text, size, overlap, chunks)


@given(**strategies)
def test_rag_ingest_chunk_text_first_and_last_content_kept(text, size, overlap):
    check(text, size, overlap)
