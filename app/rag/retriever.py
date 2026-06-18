
import re
from langsmith import traceable
from rank_bm25 import BM25Okapi
from app.rag.vector_store import vectorstore
from app.rag.chunking import create_chunks
from app.rag.reranker import rerank_documents
from app.config.llm_router import call_llm
from langsmith import traceable
from app.rag.session_manager import session_manager
from qdrant_client import models
from app.db.database import SessionLocal

from langchain_core.documents import Document

from app.db.document_repository import (
    save_document_chunks,
    get_document_chunks
)


# ─────────────────────────────────────────
# SCORE THRESHOLDS
# ─────────────────────────────────────────

VECTOR_SCORE_THRESHOLD = 0.80   # discard chunks ABOVE this cosine distance
BM25_SCORE_THRESHOLD   = 0.30  # discard chunks below this BM25 relevance score

# ─────────────────────────────────────────
# STATIC QUERY EXPANSION MAP
# Covers common legal / domain terms
# Used as fast fallback before LLM expansion
# ─────────────────────────────────────────

QUERY_MAP = {
    "lessee":           "lessee tenant occupying party",
    "lessor":           "lessor owner landlord",
    "duration":         "lease term tenure duration period",
    "rent":             "monthly rent payment consideration amount",
    "termination":      "termination cancellation expiry notice exit",
    "security deposit": "deposit advance payment security amount",
    "emd":              "earnest money deposit bid security",
    "deadline":         "last date submission due date timeline",
    "parties":          "party entity company person contractor",
    "penalty":          "penalty liquidated damages fine compensation",
    "scope":            "scope of work deliverables requirements",
    "payment":          "payment invoice billing amount consideration",
}


# ─────────────────────────────────────────
# NORMALIZE TEXT
# ─────────────────────────────────────────

def normalize_text(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9.,:/()\- ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ─────────────────────────────────────────
# QUERY EXPANSION — STATIC
# Fast, no LLM call needed
# ─────────────────────────────────────────

def expand_query_static(query: str) -> str:
    """
    Expand query using the QUERY_MAP.
    Appends synonyms for any matching keywords found.
    """
    expanded = query.lower()

    for keyword, expansion in QUERY_MAP.items():
        if keyword in expanded:
            expanded += " " + expansion

    return expanded


# ─────────────────────────────────────────
# QUERY EXPANSION — LLM
# Better coverage for domain-specific terms
# Only called if static expansion doesn't help much
# ─────────────────────────────────────────

def expand_query_with_llm(query: str, doc_type: str) -> str:
    """
    Ask LLM for 3 alternative phrasings of the query.
    Appends them to the original query for broader retrieval.
    Falls back to original query if LLM fails.
    """
    prompt = f"""
You are a document search assistant.

Generate 3 alternative phrasings of this query for searching a {doc_type} document.
The alternatives should use different words but mean the same thing.

Query: {query}

Return ONLY a comma-separated list of phrases.
No numbering. No explanation. No quotes.
Example: phrase one, phrase two, phrase three
"""
    try:
        response = call_llm(prompt)
        variants = [v.strip() for v in response.split(",") if v.strip()]
        if variants:
            expanded = query + " " + " ".join(variants[:3])
            print(f"🔍 LLM expanded query: {expanded[:150]}")
            return expanded
    except Exception as e:
        print(f"⚠️ LLM query expansion failed: {e}")

    return query  # safe fallback


# ─────────────────────────────────────────
# BUILD RAG
# Call once per document upload
# ─────────────────────────────────────────

def build_rag(
    pages_data,
    document_id,
    doc_type="other"
):
    """
    Build the vector store and BM25 index for a document.

    Steps:
    1. Clear old vectors from Qdrant
    2. Create chunks from pages_data
    3. Store chunks in Qdrant
    4. Build BM25 index from same chunks

    Parameters:
        pages_data — [{"page": 1, "text": "..."}, ...]
        doc_type   — controls chunk size config
    """

    if not pages_data:
        print("❌ No pages data provided to build_rag")
        return

    # ── Step 2: create chunks ────────────────────────────
    docs = create_chunks(
    pages_data=pages_data,
     document_id=document_id,
    doc_type=doc_type
    )

    if not docs:
        print("❌ No chunks created — check if pages have text")
        return

    print(f"✅ Total chunks: {len(docs)}")

    try:
        db = SessionLocal()

        save_document_chunks(
            db=db,
            document_id=document_id,
            chunks=docs
        )

        db.close()

        print("✅ Chunks saved to PostgreSQL")

    except Exception as e:
        print(f"❌ Failed saving chunks: {e}")

    # ── Step 3: store in Qdrant ──────────────────────────
    try:
        vectorstore.add_documents(docs)
        print("✅ Chunks stored in Qdrant")
    except Exception as e:
        print(f"❌ Qdrant storage failed: {e}")
        return

    # ── Step 4: build BM25 index ─────────────────────────
    tokenized = []
    for doc in docs:
        words = doc.page_content.lower().split()
        if words:
            tokenized.append(words)

    if not tokenized:
        print("❌ BM25 tokenization produced no tokens")
        return

    bm25 = BM25Okapi(tokenized)
    print("✅ BM25 index ready")

    session_manager.set_session(
    str(document_id),
    {
        "chunks": docs,
        "bm25": bm25,
        "doc_type": doc_type
    }
)
    
    return {
    "chunk_count": len(docs)
}


# ─────────────────────────────────────────
# RETRIEVE DOCS
# Call for every user query
# ─────────────────────────────────────────
@traceable(name="Hybrid Retriever")
def retrieve_docs(
    query: str,
    document_id: int,
    doc_type: str = "other"
) -> list:
    """
    Retrieve the most relevant chunks for a query.

    Flow:
    1. Static query expansion (QUERY_MAP)
    2. LLM query expansion (3 variants)
    3. Vector search (Qdrant, cosine similarity, threshold filtered)
    4. BM25 keyword search (threshold filtered)
    5. Merge and deduplicate results
    6. Rerank with CrossEncoder
    7. Return top chunks

    Parameters:
        query    — user's question
        doc_type — used for LLM query expansion context
    """
    session = session_manager.get_session(
    str(document_id)
)

    if not session:
        print(
        f"♻️ Rebuilding BM25 for document "
        f"{document_id}"
    )
        db = SessionLocal()
        
        stored_chunks = get_document_chunks(
        db=db,
        document_id=document_id
    )
        db.close()

        if not stored_chunks:
            print("❌ No chunks found in PostgreSQL")
            return []
        
        docs =[]

        for chunk in stored_chunks:
            docs.append(
                Document(
                    page_content=chunk.chunk_text,
                    metadata={
                        "page": chunk.page,
                        "chunk_index": chunk.chunk_index,
                        "document_id": document_id
                    }
                )
            )
      
        tokenized = [
        doc.page_content.lower().split()
        for doc in docs
    ]
        bm25 = BM25Okapi(tokenized)
        session_manager.set_session(
        str(document_id),
        {
            "chunks": docs,
            "bm25": bm25,
            "doc_type": doc_type
        }
    )
        session = session_manager.get_session(
        str(document_id)
        
    )

        print("✅ BM25 rebuilt from PostgreSQL")

    chunks = session["chunks"]
    bm25 = session["bm25"]

    # ── Step 1 & 2: query expansion ──────────────────────
    expanded = expand_query_static(query)
    expanded = expand_query_with_llm(expanded, doc_type)

    print(f"\n🔍 Original query: {query}")
    print(f"🔍 Expanded query: {expanded[:200]}")

    # ── Step 3: vector search ─────────────────────────────
    vector_docs = []
    try:
        results = vectorstore.similarity_search_with_score(
            expanded,
            k=8,
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                       key="metadata.document_id",
                       match=models.MatchValue(value=document_id)
                   )
                ]
            )
       ) 

        for doc, score in results:
            print(f"  VECTOR SCORE: {score:.4f} | Page {doc.metadata.get('page')}")
            if score <= VECTOR_SCORE_THRESHOLD:
                vector_docs.append(doc)
            else:
                print(f"    ↳ Filtered out (below {VECTOR_SCORE_THRESHOLD})")

        print(f"✅ Vector search: {len(vector_docs)} chunks passed threshold")

    except Exception as e:
        print(f"❌ Vector search failed: {e}")

    # ── Step 4: BM25 keyword search ───────────────────────
    bm25_docs = []
    if bm25:
        tokenized_query = expanded.lower().split()
        scores = bm25.get_scores(tokenized_query)

        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:6]  # get top 6, then filter

        for i in top_indices:
            score = scores[i]
            print(f"  BM25 SCORE: {score:.4f} | Page {chunks[i].metadata.get('page')}")
            if score >= BM25_SCORE_THRESHOLD:
                bm25_docs.append(chunks[i])
            else:
                print(f"    ↳ Filtered out (below {BM25_SCORE_THRESHOLD})")

        print(f"✅ BM25 search: {len(bm25_docs)} chunks passed threshold")

    # ── Step 5: merge and deduplicate ────────────────────
    combined = vector_docs + bm25_docs

    unique_docs = []
    seen = set()

    for doc in combined:
        content = doc.page_content.strip()
        if content not in seen:
            unique_docs.append(doc)
            seen.add(content)

    print(f"✅ After dedup: {len(unique_docs)} unique chunks")

    if not unique_docs:
        print("⚠️ No chunks retrieved — check thresholds or document content")
        return []
    
    print("\n===== BEFORE RERANK =====")
    for doc in unique_docs:
        print(
            f"PAGE={doc.metadata.get('page')} "
            f"CHUNK={doc.metadata.get('chunk_index')}"
        )

    # ── Step 6: rerank ────────────────────────────────────
    reranked = rerank_documents(
        query,        # use original query for reranking, not expanded
        unique_docs,
        top_k=5
    )

    print("\n===== AFTER RERANK =====")

    for doc in reranked:
        print(
            f"PAGE={doc.metadata.get('page')} "
            f"CHUNK={doc.metadata.get('chunk_index')}"
        )

    # ── Step 7: debug print ───────────────────────────────
    print("\n===== FINAL RETRIEVED CHUNKS =====")
    for i, doc in enumerate(reranked):
        page = doc.metadata.get("page", "?")
        chunk_i = doc.metadata.get("chunk_index", "?")
        print(f"\nCHUNK {i+1} | Page {page}, Index {chunk_i}")
        print(doc.page_content[:400])
        print("---")

    print(f"\n✅ Returning {len(reranked)} chunks to QA agent")
    return reranked