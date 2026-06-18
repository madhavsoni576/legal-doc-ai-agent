# app.py

import re
import os
import sys
import uuid
import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from app.utils.pdf_loader import load_document
from app.agents.graph import graph
from app.config.llm_router import stream_llm, LLMUnavailableError
from app.rag.session_manager import session_manager
from app.utils.file_hash import generate_file_hash

from app.db.document_repository import (
    get_document_by_hash,
    save_document
)

from app.db.init_db import init_db
from app.db.database import SessionLocal

init_db()
db = SessionLocal()


# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────

st.set_page_config(page_title="AI Legal Assistant", layout="wide")
st.title("📄 AI Legal Assistant")


# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────

def clean_text(text):
    text = re.sub(r"\n+", "\n", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s₹.,:-]", "", text)
    return text.strip()


def score_icon(score):
    if score >= 0.8:
        return "🟢"
    if score >= 0.6:
        return "🟡"
    return "🔴"


def build_history_text(chat_history: list) -> str:
    """Format last 3 conversation turns for the streaming prompt."""
    if not chat_history:
        return ""

    recent = chat_history[-4:-1]

    if not recent:
        return ""

    lines = ["Previous conversation:"]

    for turn in recent:
        lines.append(f"Q: {turn.get('q', '')}")
        lines.append(f"A: {turn.get('a', '')}")

    return "\n".join(lines)


# ─────────────────────────────────────────
# SESSION STATE INIT
# ─────────────────────────────────────────

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "doc_loaded" not in st.session_state:
    st.session_state.doc_loaded = False

if "eval_history" not in st.session_state:
    st.session_state.eval_history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "file_hash" not in st.session_state:
    st.session_state.file_hash = None

if "last_filename" not in st.session_state:
    st.session_state.last_filename = None

if "pages_data" not in st.session_state:
    st.session_state.pages_data = None

if "doc_text" not in st.session_state:
    st.session_state.doc_text = None

if "document_id" not in st.session_state:
    st.session_state.document_id = None    


# ─────────────────────────────────────────
# SESSION CLEANUP
# ─────────────────────────────────────────

session_manager.cleanup_expired(max_age_seconds=3600)


# ─────────────────────────────────────────
# LANGGRAPH CHECKPOINTER CONFIG
# ─────────────────────────────────────────

config = {
    "configurable": {
        "thread_id": st.session_state.thread_id
    }
}


# ─────────────────────────────────────────
# FILE UPLOAD
# ─────────────────────────────────────────

uploaded_file = st.file_uploader(
    "Upload Document",
    type=["pdf", "txt"]
)

if uploaded_file:

    # ─────────────────────────────────────
    # Generate file hash
    # ─────────────────────────────────────

    file_bytes = uploaded_file.getvalue()
    current_file_hash = generate_file_hash(file_bytes)

    # ─────────────────────────────────────
    # New file detected
    # ─────────────────────────────────────

    if st.session_state.file_hash != current_file_hash:

        # Cleanup old session vectors
        if st.session_state.thread_id:
            session_manager.delete_session(
                st.session_state.thread_id
            )

        # Reset session
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.doc_loaded = False
        st.session_state.eval_history = []
        st.session_state.last_result = None
        st.session_state.pages_data = None
        st.session_state.doc_text = None
        st.session_state.last_filename = uploaded_file.name
        st.session_state.file_hash = current_file_hash

        config = {
            "configurable": {
                "thread_id": st.session_state.thread_id
            }
        }

    # ─────────────────────────────────────
    # Save temp file
    # ─────────────────────────────────────

    file_path = f"temp_{uploaded_file.name}"

    with open(file_path, "wb") as f:
        f.write(file_bytes)

    st.success("File uploaded ✅")

    # ─────────────────────────────────────
    # Check DB for existing document
    # ─────────────────────────────────────

    existing_doc = get_document_by_hash(
        db=db,
        file_hash=current_file_hash
    )

    if existing_doc:
        st.info("📚 Existing document found in database")

        st.session_state.document_id = existing_doc.id

    # ─────────────────────────────────────
    # OCR + Text Extraction
    # ─────────────────────────────────────

    if st.session_state.pages_data is None:

        with st.spinner("Reading document... 📄"):

            st.session_state.pages_data = load_document(file_path)

            st.session_state.doc_text = clean_text(
                " ".join(
                    p["text"]
                    for p in st.session_state.pages_data
                )
            )

        # Save new document in DB
        if not existing_doc:

            document = save_document(

                db=db,
                filename=uploaded_file.name,
                file_hash=current_file_hash
            )

            st.session_state.document_id = document.id

    # Cached values
    pages_data = st.session_state.pages_data
    text = st.session_state.doc_text

    # ─────────────────────────────────────
    # Document Preview
    # ─────────────────────────────────────

    st.subheader("📄 Document Preview")
    st.write(text[:1000])

    # ─────────────────────────────────────
    # Query Input
    # ─────────────────────────────────────

    query = st.text_input(
        "Ask something about the document",
        key="qa_input"
    )

    if st.button("Analyse Document") or query:

        with st.spinner("Running AI agents... 🤖"):

            if not st.session_state.doc_loaded:

                # First run
                state = {
                    "thread_id": st.session_state.thread_id,
                    "document_id": st.session_state.document_id,
                    "text": text,
                    "pages_data": pages_data,
                    "query": query,
                    "document_id": st.session_state.document_id
                }

            else:

                # Follow-up
                state = {
                    "thread_id": st.session_state.thread_id,
                    "document_id": st.session_state.document_id,
                    "query": query,
                }

            result = graph.invoke(
                state,
                config=config
            )

            st.session_state.doc_loaded = True
            st.session_state.last_result = result

        # ─────────────────────────────────
        # Document Type
        # ─────────────────────────────────

        st.subheader("📄 Document Type")
        st.write(result.get("doc_type", "N/A"))

        # ─────────────────────────────────
        # Extracted Data
        # ─────────────────────────────────

        st.subheader("📊 Extracted Data")
        st.json(result.get("extracted_data", {}))

        # ─────────────────────────────────
        # Risk Report
        # ─────────────────────────────────

        st.subheader("⚠️ Risk Report")
        st.json(result.get("risk_report", {}))

        # ─────────────────────────────────
        # Answer
        # ─────────────────────────────────

        if query:

            context = result.get("context", "")
            chat_history = result.get("chat_history", [])
            sources = result.get("sources", [])

            history_text = build_history_text(chat_history)

            stream_prompt = f"""
You are an expert AI document assistant.

STRICT RULES:
- Answer ONLY from the document context provided below
- If the answer is not in the context, say exactly:
  "This information is not found in the document."
- Do NOT use your training knowledge
- Do NOT hallucinate
- Keep answers concise but complete

{history_text}

DOCUMENT CONTEXT:
{context[:6000]}

QUESTION:
{query}

ANSWER:
"""

            st.subheader("💬 Answer")

            try:
                answer = st.write_stream(
                    stream_llm(stream_prompt)
                )

            except LLMUnavailableError:

                answer = (
                    "⚠️ AI service temporarily unavailable."
                )

                st.error(answer)

            if sources:
                st.caption(
                    f"Sources: {', '.join(sources)}"
                )

            # ─────────────────────────────
            # Evaluation Scores
            # ─────────────────────────────

            eval_scores = result.get("eval_scores", {})

            if (
                eval_scores
                and eval_scores.get("overall", -1) != -1
            ):

                st.subheader("📊 Answer Quality")

                faith = eval_scores.get("faithfulness", 0)
                relev = eval_scores.get("relevance", 0)
                compl = eval_scores.get("completeness", 0)
                ovrl = eval_scores.get("overall", 0)

                c1, c2, c3, c4 = st.columns(4)

                with c1:
                    st.metric(
                        f"{score_icon(faith)} Faithfulness",
                        f"{faith:.0%}"
                    )
                    st.progress(faith)

                with c2:
                    st.metric(
                        f"{score_icon(relev)} Relevance",
                        f"{relev:.0%}"
                    )
                    st.progress(relev)

                with c3:
                    st.metric(
                        f"{score_icon(compl)} Completeness",
                        f"{compl:.0%}"
                    )
                    st.progress(compl)

                with c4:
                    st.metric(
                        f"{score_icon(ovrl)} Overall",
                        f"{ovrl:.0%}"
                    )
                    st.progress(ovrl)

                if faith < 0.7:
                    st.error(
                        "⚠️ Low faithfulness score detected."
                    )

                issues = eval_scores.get("issues", "")

                if (
                    issues
                    and issues.lower() != "none"
                ):
                    with st.expander(
                        "🔍 Evaluator notes"
                    ):
                        st.write(issues)

                st.session_state.eval_history.append({
                    "query": query,
                    "faithfulness": faith,
                    "relevance": relev,
                    "completeness": compl,
                    "overall": ovrl,
                })


# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────

with st.sidebar:

    if len(st.session_state.eval_history) >= 2:

        import pandas as pd

        st.subheader("📈 Score Trends")

        df = pd.DataFrame(
            st.session_state.eval_history
        )

        df.index = [
            f"Q{i+1}"
            for i in range(len(df))
        ]

        st.line_chart(
            df[
                [
                    "faithfulness",
                    "relevance",
                    "completeness"
                ]
            ]
        )

    st.divider()

    st.caption(
        f"Session: `{st.session_state.thread_id[:8]}…`"
    )

    st.caption(
        f"Doc loaded: "
        f"{'✅' if st.session_state.doc_loaded else '❌'}"
    )

    if st.session_state.pages_data:
        st.caption(
            f"Pages cached: "
            f"{len(st.session_state.pages_data)} ✅"
        )

    # ─────────────────────────────────────
    # Reset Session
    # ─────────────────────────────────────

    if st.button("🔄 New session"):

        session_manager.delete_session(
            st.session_state.thread_id
        )

        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.doc_loaded = False
        st.session_state.eval_history = []
        st.session_state.last_result = None
        st.session_state.last_filename = None
        st.session_state.pages_data = None
        st.session_state.doc_text = None
        st.session_state.file_hash = None

        st.rerun()