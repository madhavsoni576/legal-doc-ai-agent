import warnings
import logging

warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("transformers").setLevel(logging.ERROR)

from sentence_transformers import CrossEncoder


# =========================================
# LOAD RERANKER MODEL
# =========================================

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# =========================================
# RERANK DOCS
# =========================================

def rerank_documents(query, docs, top_k=3):

    if not docs:
        return []

    pairs = [
        (query, doc.page_content)
        for doc in docs
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(docs, scores),
        key=lambda x: x[1],
        reverse=True
    )

    reranked_docs = [
        doc
        for doc, score in ranked[:top_k]
    ]

    print("\n===== RERANKED DOCS =====\n")

    for i, (doc, score) in enumerate(ranked[:top_k]):

        print(f"DOC {i+1} | SCORE: {score}\n")

        print(doc.page_content[:1000])
        print("\n-------------------\n")

    return reranked_docs
