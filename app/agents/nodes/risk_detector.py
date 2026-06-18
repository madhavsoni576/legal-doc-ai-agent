# app/agents/nodes/risk_detector.py

from app.config.llm_router import call_llm, LLMUnavailableError
import logging
import json
import re

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
# KNOWN RULES
# Used as hints for LLM AND as direct
# fallback when LLM is unavailable
# ─────────────────────────────────────────

KNOWN_RULES = {
    "agreement": [
        "parties", "date", "rent or payment",
        "duration", "termination clause", "dispute resolution clause"
    ],
    "tender": [
        "project scope", "deadline", "EMD amount",
        "timeline", "eligibility criteria", "penalty clause"
    ],
    "audit": [
        "company name", "financial year",
        "auditor signature", "financial statements", "compliance status"
    ],
    "license": [
        "owner name", "validity period", "issuing authority", "license number"
    ],
    "invoice": [
        "invoice number", "vendor name", "amount", "due date", "GST number"
    ],
    "resume": [
        "candidate name", "skills", "work experience", "education", "contact info"
    ],
    "research_paper": [
        "title", "abstract", "authors", "methodology", "conclusion"
    ],
    "legal_notice": [
        "sender", "recipient", "subject matter", "demand", "response deadline"
    ],
    "medical_report": [
        "patient name", "diagnosis", "doctor name", "date", "prescription"
    ]
}

# Generic fallback rules — used when doc_type has no known rules
GENERIC_RULES = [
    "document title",
    "date",
    "parties or entities involved",
    "subject matter",
    "signatures or authorization"
]


# ─────────────────────────────────────────
# STEP 1 — LLM GENERATES RULES DYNAMICALLY
# ─────────────────────────────────────────

def generate_rules_for_doc(doc_type: str, text_sample: str) -> list:
    """
    Ask LLM to generate relevant checklist rules for this doc type.

    Falls back to KNOWN_RULES if:
    - LLM is unavailable (LLMUnavailableError)
    - LLM returns invalid JSON
    - Any other exception

    Never raises — always returns a non-empty list.
    """

    hint_rules = KNOWN_RULES.get(doc_type, [])

    prompt = f"""
You are a legal and compliance expert.

Document Type: {doc_type}

Sample text from document:
{text_sample[:1500]}

{"Known rules for this type: " + str(hint_rules) if hint_rules else "No predefined rules exist for this document type."}

Task:
Generate a list of 6-10 important elements that MUST be present in a valid {doc_type} document.
These elements will be used to assess document completeness and risk.

Return ONLY a JSON array of strings. Example:
["element 1", "element 2", "element 3"]

Do not return anything else. No explanation.
"""

    try:
        response = call_llm(prompt)

        match = re.search(r"\[.*?\]", str(response), re.DOTALL)
        if match:
            rules = json.loads(match.group())
            if isinstance(rules, list) and len(rules) > 0:
                logger.info(f"✅ Dynamic rules generated for '{doc_type}': {rules}")
                return rules

        logger.warning("⚠️ LLM returned invalid rules format — using known rules")

    except LLMUnavailableError as e:
        # LLM is down — use static known rules immediately, no retry needed
        logger.error(
            f"❌ LLM unavailable in rule generator: {e} — using known rules"
        )

    except Exception as e:
        logger.warning(f"⚠️ Rule generation failed: {e}")

    # Fallback: use known rules or generic checklist
    fallback = hint_rules or GENERIC_RULES
    logger.info(f"📋 Using fallback rules for '{doc_type}': {fallback}")
    return fallback


# ─────────────────────────────────────────
# STEP 2 — LLM CHECKS EACH RULE
# ─────────────────────────────────────────

def check_rules_with_llm(text: str, rules: list, extracted_data: dict) -> dict:
    """
    Ask LLM to check which rules are present/missing.

    Returns:
        dict with present, missing, risk_level, risk_summary
        OR None if LLM unavailable — caller falls back to keyword_fallback()
    """

    prompt = f"""
You are a legal compliance checker.

Your job is to check if the following required elements are present in the document.

Required Elements to Check:
{json.dumps(rules, indent=2)}

Extracted Structured Data (already parsed from document):
{json.dumps(extracted_data, indent=2) if extracted_data else "None"}

Document Text:
{text[:4000]}

Instructions:
- For each element, check if it is clearly present in the document or extracted data.
- Mark it as present if the information exists even if phrased differently.
- Mark it as missing if the information is completely absent.
- Risk Level:
  * "low"    → 0-1 elements missing
  * "medium" → 2-3 elements missing
  * "high"   → 4 or more elements missing

Return ONLY this JSON format, nothing else:
{{
  "present": ["element1", "element2"],
  "missing": ["element3"],
  "risk_level": "low/medium/high",
  "risk_summary": "One sentence explaining the overall risk."
}}
"""

    try:
        response = call_llm(prompt)

        match = re.search(r"\{.*\}", str(response), re.DOTALL)
        if match:
            result = json.loads(match.group())
            if all(k in result for k in ["present", "missing", "risk_level"]):
                return result

        logger.warning("⚠️ LLM returned invalid risk check format")

    except LLMUnavailableError as e:
        # Return None — risk_detection() will call keyword_fallback() instead
        logger.error(
            f"❌ LLM unavailable in rule checker: {e} — falling back to keyword check"
        )
        return None

    except Exception as e:
        logger.warning(f"⚠️ LLM rule check failed: {e}")

    return None   # None signals caller to use keyword_fallback()


# ─────────────────────────────────────────
# STEP 3 — KEYWORD FALLBACK (no LLM)
# ─────────────────────────────────────────

def keyword_fallback(text: str, rules: list, extracted_data: dict) -> dict:
    """
    Simple keyword-based rule check — runs when LLM is unavailable.
    Checks if any word from each rule appears in the document text.
    """
    text_lower = text.lower()
    extracted_str = str(extracted_data).lower() if extracted_data else ""
    full_text = text_lower + " " + extracted_str

    present = []
    missing = []

    for rule in rules:
        rule_words = rule.lower().replace("/", " ").split()
        # Check if any meaningful word (>3 chars) from rule is in text
        if any(word in full_text for word in rule_words if len(word) > 3):
            present.append(rule)
        else:
            missing.append(rule)

    total    = len(rules)
    n_miss   = len(missing)

    if n_miss == 0:
        risk = "low"
    elif n_miss <= max(1, total * 0.3):
        risk = "medium"
    else:
        risk = "high"

    return {
        "present":      present,
        "missing":      missing,
        "risk_level":   risk,
        "risk_summary": f"{n_miss} out of {total} required elements are missing."
    }


# ─────────────────────────────────────────
# MAIN FUNCTION
# ─────────────────────────────────────────

def risk_detection(text: str, doc_type: str, extracted_data: dict = None) -> dict:
    """
    Main risk detection — fully dynamic for any document type.

    Flow:
    1. Generate rules (LLM → KNOWN_RULES fallback if LLM down)
    2. Check rules against document (LLM → keyword fallback if LLM down)
    3. Always returns a complete result dict — never raises

    Parameters:
        text           — full document text
        doc_type       — from classify_document()
        extracted_data — from extract_data() + validate_data()
    """

    logger.info(f"\n===== RISK DETECTION: {doc_type.upper()} =====")

    if not text or not text.strip():
        return {
            "present":      [],
            "missing":      [],
            "risk_level":   "unknown",
            "risk_summary": "No document text provided.",
            "rules_used":   []
        }

    # Step 1 — get rules (LLM or known rules fallback)
    rules = generate_rules_for_doc(doc_type, text[:1500])
    logger.info(f"📋 Rules to check ({len(rules)}): {rules}")

    # Step 2 — LLM checks the rules (returns None if LLM unavailable)
    result = check_rules_with_llm(text, rules, extracted_data or {})

    if result:
        result["rules_used"] = rules
        logger.info(f"✅ Risk Level: {result['risk_level']}")
        return result

    # Step 3 — keyword fallback (no LLM needed)
    logger.warning("⚠️ Using keyword fallback for risk detection")
    fallback = keyword_fallback(text, rules, extracted_data or {})
    fallback["rules_used"] = rules
    return fallback