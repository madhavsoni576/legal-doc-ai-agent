from rank_bm25 import BM25Okapi

bm25_index = None

def rebuild_bm25(chunks):
    global bm25_index

    corpus = [
        chunk.chunk_text.split()
        for chunk in chunks
    ]

    bm25_index = BM25Okapi(corpus)

    return bm25_index