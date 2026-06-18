# app/agents/graph.py

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from app.agents.state import AgentState
from app.agents.doc_agent import doc_agent
from app.agents.risk_agent import risk_agent
from app.agents.rag_agent import rag_agent
from app.agents.qa_agent import qa_agent
from app.agents.tool_agent import tool_agent


# ─────────────────────────────────────────
# ROUTER — runs after rag_agent
#
# Decides whether to go to:
#   qa_agent   — answer a question from document context
#   tool_agent — perform an action (schedule, file case, etc.)
#   END        — no query, just analysis (doc type + risk)
# ─────────────────────────────────────────

# Keywords that mean the user wants to DO something, not just ask
TOOL_TRIGGERS = [
    "schedule",
    "ticket",
    "file case",
    "book",
    "arbitration",
    "create case",
    "raise",
    "submit",
    "open case",
    "register"
]


def route_after_rag(state: AgentState) -> str:
    """
    Conditional router after RAG agent.

    Returns the name of the next node:
    - "tool_agent" if query looks like an action request
    - "qa_agent"   if query looks like a question
    - END          if there is no query
    """
    query = state.get("query", "").lower().strip()

    # No query → user just wants analysis (doc type + risk report)
    if not query:
        return END

    # Action-style query → tool agent
    if any(trigger in query for trigger in TOOL_TRIGGERS):
        print(f"🔧 Routing to tool_agent (matched action trigger)")
        return "tool_agent"

    # Default → QA
    print(f"💬 Routing to qa_agent")
    return "qa_agent"


# ─────────────────────────────────────────
# BUILD GRAPH
# ─────────────────────────────────────────
def initial_router(state: AgentState) -> str:
    """
    Decide whether to:
    1. Run full ingestion pipeline
    2. Skip directly to retrieval/QA
    """

    # Document already processed?
    if state.get("document_processed"):

        print("⚡ Skipping ingestion pipeline")

        return "rag_agent"

    print("📄 Running full ingestion pipeline")

    return "doc_agent"

builder = StateGraph(AgentState)

# ── Register nodes ───────────────────────
builder.add_node("doc_agent",  doc_agent)
builder.add_node("risk_agent", risk_agent)
builder.add_node("rag_agent",  rag_agent)
builder.add_node("qa_agent",   qa_agent)
builder.add_node("tool_agent", tool_agent)

builder.set_conditional_entry_point(
    initial_router,
    {
        "doc_agent": "doc_agent",
        "rag_agent": "rag_agent"
    }
)

# ── Linear edges ─────────────────────────
# doc_agent → risk_agent → rag_agent
builder.add_edge("doc_agent",  "risk_agent")
builder.add_edge("risk_agent", "rag_agent")

# ── Conditional edge after rag_agent ─────
# Decides: qa_agent OR tool_agent OR END
builder.add_conditional_edges(
    "rag_agent",
    route_after_rag,
    {
        "qa_agent":   "qa_agent",
        "tool_agent": "tool_agent",
        END:          END
    }
)

# ── Terminal edges ────────────────────────
builder.add_edge("qa_agent",   END)
builder.add_edge("tool_agent", END)

# ─────────────────────────────────────────
# CHECKPOINTER
#
# MemorySaver stores state in RAM — survives
# within a session but resets on server restart.
# For persistence across restarts, swap to:
#   from langgraph.checkpoint.sqlite import SqliteSaver
#   checkpointer = SqliteSaver.from_conn_string("checkpoints.db")
# ─────────────────────────────────────────

checkpointer = MemorySaver()

graph = builder.compile(checkpointer=checkpointer)   # ← one argument added

print("✅ LangGraph compiled with checkpointing")

