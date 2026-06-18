
# app/agents/rag_agent.py
import time
from app.rag.retriever import build_rag, retrieve_docs

from app.db.database import SessionLocal
from app.db.document_repository import (
    update_document_status,
    update_document_indexing
)

start = time.time()
def rag_agent(state: dict) -> dict:
    """
    RAG Agent — builds vector store and retrieves relevant chunks.

    Flow:
    1. On first call → build Qdrant + BM25 index from pages_data
    2. If user has a query → retrieve top chunks
    3. Join chunk text into context string for QA agent

    State reads:  pages_data, query, doc_type, vector_ready
    State writes: context, context_docs, vector_ready
    """

    pages_data = state.get("pages_data", [])
    document_id = state.get("document_id")
    query      = state.get("query", "")
    doc_type   = state.get("doc_type", "other")

    # ── Build index (only once per document) ──────────────
    if not state.get("vector_ready"):
        print("\n===== RAG AGENT: BUILDING INDEX =====")

        if not pages_data:
            print("❌ No pages_data in state — cannot build RAG")
            return {
                **state,
                "context": "",
                "context_docs": [],
                "vector_ready": False,
                "error": "rag_agent: pages_data is empty"
            }

        try:
            
            db = SessionLocal()

            update_document_status(
                db=db,
                document_id=document_id,
                status="processing"
           ) 
                
            # Pass doc_type so chunking uses the right chunk size
            result = build_rag(pages_data=pages_data,  document_id=document_id, doc_type=doc_type)
            print("BUILD_RAG RESULT =", result)
            print("✅ RAG index built successfully")

            print(
                f"Updating DB -> "
                f"document_id={document_id}, "
                f"chunk_count={result['chunk_count']}"
                )

            update_document_indexing(
                db=db,
                document_id=document_id,
                chunk_count=result["chunk_count"]
           )

            db.close()

        except Exception as e:
            try:
                update_document_status(
                    db=db,
                    document_id=document_id,
                    status="failed"
                )
                db.close()
            except Exception as inner_e:
                print(f"❌ Failed to update document status: {inner_e}")
            print(f"❌ build_rag failed: {e}")
            return {
                **state,
                "context": "",
                "context_docs": [],
                "vector_ready": False,
                "error": f"rag_agent build failed: {str(e)}"
            }

    # ── Retrieve chunks for user query ────────────────────
    if query.strip():
        print(f"\n===== RAG AGENT: RETRIEVING FOR QUERY =====")
        print(f"Query: {query}")

        try:
            docs = retrieve_docs(query=query, document_id=document_id, doc_type=doc_type )

            # Join chunk texts with separator for clear boundaries
            context = "\n\n---\n\n".join([
                doc.page_content
                for doc in docs
            ])

            print(f"\n===== RAG CONTEXT PREVIEW =====")
            print(context[:1000])
            print(f"===== END CONTEXT PREVIEW =====")
            
            return {
                **state,
                "context_docs":  docs,
                "context":       context,
                "vector_ready":  True
            }

        except Exception as e:
            print(f"❌ retrieve_docs failed: {e}")
            return {
                **state,
                "context":      "",
                "context_docs": [],
                "vector_ready": True,
                "error":        f"rag_agent retrieval failed: {str(e)}"
            }
    print(f"⏱️ RAG_AGENT = {time.time()-start:.2f}s")
    # No query — just mark index as ready
    return {
        **state,
        "vector_ready": True
    }