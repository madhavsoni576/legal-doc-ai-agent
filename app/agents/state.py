

from typing import TypedDict, List, Dict, Any, Optional


class AgentState(TypedDict):

    # ─── INPUT ───────────────────────────────────────────
    # Raw merged text from all pages
    text: str

    # List of dicts: [{"page": 1, "text": "..."}]
    pages_data: List[Dict]

    # User's question
    query: str

    # Thread ID for session management
    thread_id: str

    # Database document identifier
    document_id: int

    document_processed: bool

    # ─── DOC AGENT OUTPUT ────────────────────────────────
    # One of: agreement, tender, audit, invoice, resume,
    # research_paper, legal_notice, license,
    # technical_document, medical_report, other
    doc_type: str

    # Structured fields extracted from the document
    extracted_data: Dict

    # ─── RISK AGENT OUTPUT ───────────────────────────────
    # {"present": [], "missing": [], "risk_level": "low/medium/high",
    #  "risk_summary": "...", "rules_used": []}
    risk_report: Dict

    # ─── RAG AGENT OUTPUT ────────────────────────────────
    # True once vectors are built — prevents rebuilding on
    # every graph invocation
    vector_ready: bool

    # Retrieved LangChain Document objects
    context_docs: List[Any]

    # Plain text joined from context_docs — fed to LLM
    context: str

    # ─── QA AGENT OUTPUT ─────────────────────────────────
    # Final answer string
    answer: str

    # Citation strings: ["Page 3, Chunk 1", ...]
    sources: List[str]

    # ─── CONVERSATION MEMORY ─────────────────────────────
    # Last N turns: [{"q": "...", "a": "..."}, ...]
    chat_history: List[Dict]

    # ─── EVALUATION ──────────────────────────────────────
    # {"faithfulness": 0.9, "relevance": 0.8, "completeness": 0.7}
    eval_scores: Dict

    # ─── ERROR TRACKING ──────────────────────────────────
    # Set by any agent that catches an exception
    error: Optional[str]