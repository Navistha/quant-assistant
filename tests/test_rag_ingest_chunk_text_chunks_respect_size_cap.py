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


@given(**strategies)
def test_rag_ingest_chunk_text_chunks_respect_size_cap(text, size, overlap):
    assume(overlap < size)
    chunks = chunk_text(text, size, overlap)
    for c in chunks:
        assert len(c) <= size, (text, size, overlap, c, chunks)
