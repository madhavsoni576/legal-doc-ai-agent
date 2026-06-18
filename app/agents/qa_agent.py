# app/agents/qa_agent.py
import time
from app.config.llm_router import call_llm, LLMUnavailableError
from app.agents.nodes.evaluator import evaluate_answer
import logging
import threading

logger = logging.getLogger(__name__)
start = time.time()

# ─────────────────────────────────────────
# CONTEXT LIMIT
# 6000 chars ≈ 1500 tokens — safe for Gemini
# Keeps first 4000 + last 2000 so both the
# intro AND conclusion of docs are covered
# ─────────────────────────────────────────

MAX_CONTEXT_CHARS = 6000


def _truncate_context(context: str) -> str:
    """
    Smart context truncation.
    Keeps beginning AND end to avoid losing
    critical info at document boundaries.
    """
    if len(context) <= MAX_CONTEXT_CHARS:
        return context

    return (
        context[:4000]
        + "\n\n[... middle section truncated ...]\n\n"
        + context[-2000:]
    )


def _build_history_text(chat_history: list) -> str:
    """
    Format last 3 conversation turns for injection into prompt.
    Gives the LLM context for follow-up questions.
    """
    if not chat_history:
        return ""

    recent = chat_history[-3:]

    lines = ["Previous conversation:"]
    for turn in recent:
        lines.append(f"Q: {turn.get('q', '')}")
        lines.append(f"A: {turn.get('a', '')}")
        lines.append("")

    return "\n".join(lines)


def _build_sources(docs: list) -> list:
    """
    Build deduplicated citation strings from chunk metadata.
    Uses printed_page (actual page number shown in document).
    """
    seen    = set()
    sources = []

    for doc in docs:
        printed = doc.metadata.get("printed_page", doc.metadata.get("page", "N/A"))
        label   = f"Page {printed}"

        if label not in seen:
            sources.append(label)
            seen.add(label)

    return sources


# ─────────────────────────────────────────
# BACKGROUND EVALUATOR
#
# Runs evaluate_answer() in a daemon thread
# so the user gets their answer immediately.
# Eval scores are written into scores_holder
# and read by the agent after a max 8s wait.
# ─────────────────────────────────────────

def _run_eval_in_background(
    query: str,
    context: str,
    answer: str,
    scores_holder: dict
):
    """
    Target function for the eval background thread.
    Writes results into scores_holder["scores"].
    """
    try:
        scores = evaluate_answer(query, context, answer)
        scores_holder["scores"] = scores
        logger.info(f"📊 Background eval complete: {scores}")
    except Exception as e:
        logger.warning(f"⚠️ Background eval failed: {e}")
        scores_holder["scores"] = {
            "faithfulness":  -1,
            "relevance":     -1,
            "completeness":  -1,
            "overall":       -1,
            "issues":        f"eval thread failed: {str(e)}"
        }


# ─────────────────────────────────────────
# MAIN QA AGENT
# ─────────────────────────────────────────

def qa_agent(state: dict) -> dict:
    """
    QA Agent — generates an answer from retrieved context.

    Flow:
    1. Read context from rag_agent output
    2. Inject conversation history for follow-up support
    3. Call LLM with strict grounding prompt
    4. Append citations
    5. Run evaluator in background thread
    6. Update chat_history for next turn

    State reads:  query, context, context_docs, chat_history
    State writes: answer, sources, chat_history, eval_scores

    Error handling:
    - LLMUnavailableError → returns user-friendly unavailable message
    - Any other Exception → returns generic error message
    - Both cases write eval_scores: -1 to signal eval was skipped
    """

    query = state.get("query", "")
    thread_id = state.get("thread_id")
    context      = state.get("context", "")
    docs         = state.get("context_docs", [])
    chat_history = state.get("chat_history", [])

    logger.info("\n===== QA AGENT =====")
    logger.info(f"Query: {query}")
    logger.info(f"Context length: {len(context)} chars")
    logger.info(f"Chunks available: {len(docs)}")
    logger.info(f"History turns: {len(chat_history)}")

    # ── Guard: no context ─────────────────────────────────
    if not context or not context.strip():
        return {
            **state,
            "answer":      "I could not find relevant content in the document to answer this question.",
            "sources":     [],
            "eval_scores": {}
        }

    # ── Guard: no query ───────────────────────────────────
    if not query or not query.strip():
        return {
            **state,
            "answer":      "No question was provided.",
            "sources":     [],
            "eval_scores": {}
        }

    # ── Prepare inputs ────────────────────────────────────
    truncated_context = _truncate_context(context)
    history_text      = _build_history_text(chat_history)
    sources           = _build_sources(docs)
    sources_text      = "\n".join(sources)

    # ── Build prompt ──────────────────────────────────────
    prompt = f"""
You are an expert AI document assistant.

Your job is to answer questions about a document accurately and concisely.

STRICT RULES:
- Answer ONLY from the document context provided below
- If the answer is not in the context, say exactly: "This information is not found in the document."
- Do NOT use your training knowledge to fill gaps
- Do NOT make up numbers, dates, or names
- Keep answers concise but complete
- If the question refers to a previous answer, use the conversation history

{history_text}

DOCUMENT CONTEXT:
{truncated_context}

QUESTION:
{query}

ANSWER:
"""

    # ── Call LLM ──────────────────────────────────────────
    try:
        answer = call_llm(prompt)
        logger.info(f"✅ LLM answer received ({len(answer)} chars)")

    except LLMUnavailableError as e:
        # Both Gemini and Ollama are completely down
        # Return a clear message — do NOT return empty string
        logger.error(f"❌ LLM unavailable in qa_agent: {e}")
        return {
            **state,
            "answer": (
                "⚠️ The AI service is temporarily unavailable. "
                "Please try again in a moment."
            ),
            "sources":     [],
            "eval_scores": {
                "faithfulness":  -1,
                "relevance":     -1,
                "completeness":  -1,
                "overall":       -1,
                "issues":        "LLM unavailable — answer not generated"
            }
        }

    except Exception as e:
        # Unexpected error — network, timeout, etc.
        logger.error(f"❌ Unexpected LLM error in qa_agent: {e}")
        return {
            **state,
            "answer": "An unexpected error occurred. Please try again.",
            "sources":     [],
            "eval_scores": {
                "faithfulness":  -1,
                "relevance":     -1,
                "completeness":  -1,
                "overall":       -1,
                "issues":        f"unexpected error: {str(e)}"
            }
        }

    # ── Append sources to answer ──────────────────────────
    if sources_text:
        answer = answer.strip() + f"\n\nSources: {', '.join(sources)}"

    # ── Update conversation history ───────────────────────
    updated_history = chat_history + [
        {"q": query, "a": answer}
    ]

    # ── Run evaluator in background thread ────────────────
    # scores_holder is a mutable dict shared between threads
    scores_holder = {"scores": None}

    eval_thread = threading.Thread(
        target=_run_eval_in_background,
        args=(query, truncated_context, answer, scores_holder),
        daemon=True    # thread dies automatically if main process exits
    )
    eval_thread.start()

    # Wait max 8 seconds for eval
    # If eval is slower than 8s, we skip it and return -1 scores
    # This prevents eval from adding latency to the user's answer
    eval_thread.join(timeout=8)

    eval_scores = scores_holder.get("scores") or {
        "faithfulness":  -1,
        "relevance":     -1,
        "completeness":  -1,
        "overall":       -1,
        "issues":        "eval timed out (>8s)"
    }

    logger.info(f"📊 Final eval scores: {eval_scores}")
    logger.info("===== QA AGENT DONE =====")
    
    print(f"⏱️ QA_AGENT = {time.time()-start:.2f}s")
    return {
        **state,
        "answer":       answer,
        "sources":      sources,
        "chat_history": updated_history,
        "eval_scores":  eval_scores
    }