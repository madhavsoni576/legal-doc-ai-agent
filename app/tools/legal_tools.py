# app/tools/legal_tools.py

from langchain_core.tools import tool
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
# THEORY: @tool decorator
#
# When you decorate a function with @tool:
# 1. LangChain reads the function signature + docstring
# 2. It generates a JSON schema describing the tool
# 3. That schema is sent to the LLM alongside the query
# 4. The LLM returns a structured ToolCall with argument values
# 5. LangChain executes the function with those arguments
#
# The docstring IS the tool description — write it clearly
# because the LLM uses it to decide WHEN to call the tool.
# ─────────────────────────────────────────


@tool
def schedule_arbitration(
    parties: str,
    dispute_subject: str,
    preferred_date: str = "",
) -> str:
    """
    Schedule an arbitration session between two parties for a legal dispute.
    Use this when the user wants to book, schedule, set up, or arrange
    an arbitration hearing or session.

    Args:
        parties:          Names of the two parties involved (e.g. "ABC Corp vs XYZ Ltd")
        dispute_subject:  Brief description of the dispute (e.g. "breach of contract")
        preferred_date:   Preferred date string if mentioned (e.g. "15 July 2025"), or empty string
    """
    # In production: call your calendar API or case management system here
    session_id = f"ARB-{datetime.now().strftime('%Y%m%d%H%M%S')}"

    if preferred_date:
        scheduled = preferred_date
    else:
        # Default: 7 days from today
        scheduled = (datetime.now() + timedelta(days=7)).strftime("%d %B %Y")

    result = {
        "status":         "scheduled",
        "session_id":     session_id,
        "parties":        parties,
        "subject":        dispute_subject,
        "scheduled_date": scheduled,
        "venue":          "Virtual (link will be emailed)",
        "next_step":      "Confirmation notice will be sent to both parties within 24 hours."
    }

    logger.info(f"✅ Arbitration scheduled: {session_id}")
    return (
        f"✅ Arbitration session scheduled.\n"
        f"Session ID: {session_id}\n"
        f"Parties: {parties}\n"
        f"Subject: {dispute_subject}\n"
        f"Date: {scheduled}\n"
        f"Next step: {result['next_step']}"
    )


@tool
def file_case(
    case_type: str,
    parties: str,
    description: str,
    urgency: str = "normal",
) -> str:
    """
    File a new legal case or complaint in the case management system.
    Use this when the user wants to file, register, open, create, or submit a case.

    Args:
        case_type:   Type of case (e.g. "breach of contract", "rent dispute", "cheating")
        parties:     Parties involved (e.g. "Plaintiff: Ram Singh, Defendant: XYZ Ltd")
        description: Brief description of the matter being filed
        urgency:     "urgent" or "normal" — affects processing priority
    """
    case_id = f"CASE-{datetime.now().strftime('%Y%m%d%H%M%S')}"

    result = (
        f"✅ Case filed successfully.\n"
        f"Case ID: {case_id}\n"
        f"Type: {case_type}\n"
        f"Parties: {parties}\n"
        f"Urgency: {urgency}\n"
        f"Description: {description}\n"
        f"Next step: You will receive a case number and hearing date within 3 working days."
    )

    logger.info(f"✅ Case filed: {case_id}")
    return result


@tool
def raise_ticket(
    issue_summary: str,
    document_reference: str = "",
    priority: str = "medium",
) -> str:
    """
    Raise a support ticket for a legal document issue or query.
    Use this when the user wants to raise, create, open, or submit a ticket
    or report a problem with a document.

    Args:
        issue_summary:       Brief description of the issue or query
        document_reference:  Document name or ID if relevant (optional)
        priority:            "low", "medium", or "high"
    """
    ticket_id = f"TKT-{datetime.now().strftime('%Y%m%d%H%M%S')}"

    result = (
        f"✅ Support ticket raised.\n"
        f"Ticket ID: {ticket_id}\n"
        f"Issue: {issue_summary}\n"
        f"Document: {document_reference or 'Not specified'}\n"
        f"Priority: {priority}\n"
        f"Next step: A legal assistant will respond within 1 business day."
    )

    logger.info(f"✅ Ticket raised: {ticket_id}")
    return result


@tool
def summarize_obligations(
    party_name: str,
    extracted_data: str,
) -> str:
    """
    Summarize the legal obligations of a specific party from a document.
    Use this when the user asks what obligations, duties, or responsibilities
    a party has under the agreement.

    Args:
        party_name:     Name of the party whose obligations to summarize
        extracted_data: Relevant extracted text from the document
    """
    # In production: run another LLM call focused on obligation extraction
    return (
        f"📋 Obligation summary for {party_name}:\n"
        f"Based on the document, the obligations are derived from:\n"
        f"{extracted_data[:500]}\n\n"
        f"Note: For a full legal review, consult a qualified advocate."
    )


# ─────────────────────────────────────────
# EXPORT — used by tool_agent
# ─────────────────────────────────────────

ALL_TOOLS = [
    schedule_arbitration,
    file_case,
    raise_ticket,
    summarize_obligations,
]