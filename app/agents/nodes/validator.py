# app/agents/nodes/validator.py

from app.config.llm_router import call_llm, LLMUnavailableError
import logging
import json
import re

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# DOC-TYPE SPECIFIC REGEX FIXERS
#
# Pure Python — no LLM calls — never fail due to LLM being down.
# Each function takes (data, text) and returns corrected data.
# ─────────────────────────────────────────────────────────────────

def _fix_agreement(data: dict, text: str) -> dict:
    corrected = data.copy()

    # Fix rent — look for ₹ or Rs. followed by digits
    if not corrected.get("rent"):
        match = re.search(r"(?:rs\.?|₹)\s?([\d,]+)", text.lower())
        if match:
            corrected["rent"] = match.group(1)

    # Fix duration — look for "11 months" or "2 years"
    if not corrected.get("duration"):
        match = re.search(r"(\d+\s+(?:year|month)s?)", text.lower())
        if match:
            corrected["duration"] = match.group(1)

    # Fix location — look for "situated at" or "located at"
    if not corrected.get("location"):
        match = re.search(
            r"(?:situated at|located at|premises at)\s([a-zA-Z0-9 ,\-]+)",
            text.lower()
        )
        if match:
            corrected["location"] = match.group(1).strip()

    # Fix parties — look for Mr./Mrs./M/s followed by names
    if not corrected.get("parties"):
        matches = re.findall(
            r"(mrs?\.?|m/s\.?|company)\s+[\w\s,.\(\)-]+",
            text,
            re.IGNORECASE
        )
        if len(matches) >= 2:
            corrected["parties"] = {
                "party_1": matches[0].strip(),
                "party_2": matches[1].strip()
            }

    # Fix security deposit
    if not corrected.get("security_deposit"):
        match = re.search(
            r"(?:security deposit|advance|deposit)\s*(?:of|:)?\s*(?:rs\.?|₹)?\s*([\d,]+)",
            text.lower()
        )
        if match:
            corrected["security_deposit"] = match.group(1)

    return corrected


def _fix_invoice(data: dict, text: str) -> dict:
    corrected = data.copy()

    # Fix total amount
    if not corrected.get("total_amount"):
        match = re.search(
            r"(?:total|grand total|amount due|net payable)\s*[:\-]?\s*(?:rs\.?|₹)?\s*([\d,]+)",
            text.lower()
        )
        if match:
            corrected["total_amount"] = match.group(1)

    # Fix invoice number
    if not corrected.get("invoice_number"):
        match = re.search(
            r"(?:invoice\s*(?:no|number|#))[:\s]+([a-zA-Z0-9\-\/]+)",
            text.lower()
        )
        if match:
            corrected["invoice_number"] = match.group(1).upper()

    # Fix GST number — Indian format: 15 alphanumeric chars
    if not corrected.get("gst_number"):
        match = re.search(
            r"\b[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}\b",
            text
        )
        if match:
            corrected["gst_number"] = match.group(0)

    return corrected


def _fix_tender(data: dict, text: str) -> dict:
    corrected = data.copy()

    # Fix EMD amount
    if not corrected.get("emd_amount"):
        match = re.search(
            r"(?:emd|earnest money deposit)\s*[:\-]?\s*(?:rs\.?|₹)?\s*([\d,]+)",
            text.lower()
        )
        if match:
            corrected["emd_amount"] = match.group(1)

    # Fix deadline
    if not corrected.get("deadline"):
        match = re.search(
            r"(?:last date|due date|submission date|deadline)\s*[:\-]?\s*"
            r"(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})",
            text.lower()
        )
        if match:
            corrected["deadline"] = match.group(1)

    return corrected


# ─────────────────────────────────────────────────────────────────
# LLM FALLBACK — fixes multiple missing fields at once
# Only triggered when 2+ fields are still missing after regex
# ─────────────────────────────────────────────────────────────────

def _llm_fix(data: dict, text: str, doc_type: str) -> dict:
    """
    Ask LLM to fill remaining missing fields.

    If LLM is unavailable → returns whatever regex already fixed.
    Partial data is always better than crashing the pipeline.
    """
    corrected = data.copy()

    missing_fields = [k for k, v in corrected.items() if not v]

    if len(missing_fields) < 2:
        # Not worth an LLM call for 0-1 missing fields
        return corrected

    try:
        prompt = f"""
You are a document extraction assistant.

The following fields are missing from a {doc_type} document.
Use the document text to fill them in.
If a field is genuinely not in the document, keep it as null.

Missing fields: {missing_fields}

Current extracted data:
{json.dumps(data, indent=2)}

Document text:
{text[:2500]}

Return ONLY valid JSON with the same keys as the current extracted data.
No explanation. No markdown.
"""
        response = call_llm(prompt)

        match = re.search(r"\{.*\}", str(response), re.DOTALL)
        if match:
            llm_data = json.loads(match.group())

            # Only fill fields that are still empty — never overwrite good data
            for key in llm_data:
                if key in corrected and not corrected[key] and llm_data[key]:
                    corrected[key] = llm_data[key]

            fixed_count = len([k for k in missing_fields if corrected.get(k)])
            logger.info(f"✅ LLM fixed {fixed_count} missing fields")

    except LLMUnavailableError as e:
        # LLM is down — return whatever regex already corrected
        # This is intentional: partial data beats a crash
        logger.error(
            f"❌ LLM unavailable in validator: {e} — returning regex-fixed data as-is"
        )

    except json.JSONDecodeError as e:
        logger.warning(f"⚠️ JSON parse error in LLM fix: {e}")

    except Exception as e:
        logger.warning(f"⚠️ LLM fix failed: {e}")

    return corrected   # always return — never raise


# ─────────────────────────────────────────────────────────────────
# MAIN FUNCTION
# ─────────────────────────────────────────────────────────────────

def validate_data(data: dict, text: str, doc_type: str = "other") -> dict:
    """
    Validate and fix extracted data.

    Flow:
    1. Run doc-type specific regex fixers (pure Python — always works)
    2. If 2+ fields still missing → LLM fix (skipped if LLM unavailable)
    3. Return corrected data — never raises, never returns None

    Parameters:
        data     — output from extract_data()
        text     — full document text
        doc_type — from classify_document()
    """

    if not data:
        logger.warning("⚠️ No data to validate — returning empty dict")
        return {}

    logger.info(f"\n===== VALIDATOR: {doc_type.upper()} =====")
    logger.info(f"Fields before fix: {list(data.keys())}")

    # Step 1 — doc-type specific regex fixes (no LLM, always safe)
    if doc_type == "agreement":
        data = _fix_agreement(data, text)

    elif doc_type == "invoice":
        data = _fix_invoice(data, text)

    elif doc_type == "tender":
        data = _fix_tender(data, text)

    # Other doc types: LLM extraction is usually sufficient
    # Add _fix_X() functions here as you encounter edge cases

    # Step 2 — LLM fix for remaining missing fields
    # Safe: _llm_fix catches LLMUnavailableError internally
    data = _llm_fix(data, text, doc_type)

    logger.info("✅ Validation complete")
    return data