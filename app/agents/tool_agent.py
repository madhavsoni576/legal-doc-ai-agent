# app/agents/tool_agent.py

import json
import logging
from langchain_core.messages import HumanMessage, ToolMessage

from app.tools.legal_tools import ALL_TOOLS
from app.config.llm_router import get_gemini_model, LLMUnavailableError

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
# THEORY: how LangChain function calling works
#
# llm.bind_tools(tools) tells Gemini about the tools.
# When invoked, Gemini returns either:
#   a) A normal text response (it handled it without a tool)
#   b) A ToolCall object: {name: "schedule_arbitration", args: {...}}
#
# We detect which case we got, execute the tool if needed,
# then send the result back to the LLM for a natural response.
# ─────────────────────────────────────────

# Build the tool map for fast lookup by name
TOOL_MAP = {tool.name: tool for tool in ALL_TOOLS}

# Bind tools to the Gemini model once at import time
# This sends tool schemas to Gemini on every call
_llm = get_gemini_model()
llm_with_tools = _llm.bind_tools(ALL_TOOLS)


def _execute_tool_call(tool_call: dict) -> str:
    """
    Execute a single tool call returned by the LLM.

    Args:
        tool_call: {"name": "schedule_arbitration", "args": {...}, "id": "..."}

    Returns:
        Tool output as a string
    """
    tool_name = tool_call.get("name", "")
    tool_args = tool_call.get("args", {})

    tool_fn = TOOL_MAP.get(tool_name)

    if not tool_fn:
        logger.warning(f"⚠️ LLM requested unknown tool: {tool_name}")
        return f"Tool '{tool_name}' is not available."

    logger.info(f"🔧 Executing tool: {tool_name} with args: {tool_args}")

    try:
        result = tool_fn.invoke(tool_args)
        logger.info(f"✅ Tool {tool_name} succeeded")
        return str(result)
    except Exception as e:
        logger.error(f"❌ Tool {tool_name} failed: {e}")
        return f"Tool execution failed: {str(e)}"


def _build_context_message(state: dict) -> str:
    """
    Give the LLM context from the document so it can
    extract meaningful arguments (party names, dispute type etc.)
    instead of asking the user to re-type them.
    """
    extracted = state.get("extracted_data", {})
    doc_type  = state.get("doc_type", "")
    query     = state.get("query", "")

    context_parts = [f"User request: {query}"]

    if doc_type:
        context_parts.append(f"Document type: {doc_type}")

    if extracted:
        # Give LLM the structured data so it can fill tool args
        context_parts.append(
            f"Extracted document data:\n{json.dumps(extracted, indent=2)}"
        )

    return "\n\n".join(context_parts)


def tool_agent(state: dict) -> dict:
    """
    Tool Agent — uses LLM function calling to decide which tool to run.

    Flow:
    1. Build a context message combining user query + extracted document data
    2. Send to Gemini with tools bound — LLM decides which tool fits
    3. If LLM returns tool calls → execute each tool
    4. Send tool results back to LLM → get a natural language response
    5. If LLM returns plain text (no tool needed) → use that directly

    State reads:  query, extracted_data, doc_type
    State writes: answer
    """

    query = state.get("query", "")
    logger.info(f"\n===== TOOL AGENT =====")
    logger.info(f"Query: {query}")

    if not query.strip():
        return {**state, "answer": "No action requested."}

    # ── Step 1: Build context message ─────────────────────
    context_message = _build_context_message(state)

    # ── Step 2: LLM decides which tool to call ────────────
    try:
        response = llm_with_tools.invoke([HumanMessage(content=context_message)])
    except LLMUnavailableError as e:
        logger.error(f"❌ LLM unavailable in tool_agent: {e}")
        return {
            **state,
            "answer": "AI service is temporarily unavailable. Please try again."
        }
    except Exception as e:
        logger.error(f"❌ tool_agent LLM call failed: {e}")
        return {
            **state,
            "answer": f"Tool agent encountered an error: {str(e)}"
        }

    # ── Step 3: Check if LLM wants to call tools ─────────
    tool_calls = getattr(response, "tool_calls", [])

    # No tool calls — LLM handled it with plain text
    if not tool_calls:
        logger.info("💬 LLM responded without tool call")
        return {
            **state,
            "answer": response.content or "I could not determine which action to take."
        }

    # ── Step 4: Execute each tool call ────────────────────
    logger.info(f"🔧 LLM requested {len(tool_calls)} tool call(s)")

    tool_results = []
    messages = [HumanMessage(content=context_message), response]

    for tool_call in tool_calls:
        tool_output = _execute_tool_call(tool_call)
        tool_results.append(tool_output)

        # Append ToolMessage so LLM has full context for its final response
        messages.append(
            ToolMessage(
                content=tool_output,
                tool_call_id=tool_call.get("id", ""),
            )
        )

    # ── Step 5: Send tool results back for natural response
    try:
        final_response = llm_with_tools.invoke(messages)
        final_answer = final_response.content
    except Exception as e:
        # If final LLM call fails, just return raw tool output
        logger.warning(f"⚠️ Final LLM call failed, returning raw tool output: {e}")
        final_answer = "\n\n".join(tool_results)

    logger.info(f"✅ Tool agent complete")
    logger.info(f"Answer preview: {final_answer[:200]}")

    return {
        **state,
        "answer": final_answer
    }