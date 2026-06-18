# app/agents/nodes/classifier.py

from app.config.llm_router import call_llm, LLMUnavailableError
import logging
from langsmith import traceable

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
# ALLOWED CATEGORIES
# ─────────────────────────────────────────

ALLOWED_CATEGORIES = [
    "agreement",
    "tender",
    "audit",
    "invoice",
    "resume",
    "research_paper",
    "legal_notice",
    "license",
    "technical_document",
    "medical_report",
    "other"
]


# ─────────────────────────────────────────
# KEYWORD FALLBACK MAP
# Used when LLM classification fails OR
# when LLM is completely unavailable
# ─────────────────────────────────────────

KEYWORD_MAP = {
    "agreement":          ["rent", "lease", "tenant", "landlord", "lessee", "lessor", "tenancy"],
    "tender":             ["tender", "bid", "emd", "earnest money", "rfq", "contractor", "procurement"],
    "invoice":            ["invoice", "gst", "bill to", "payable", "vendor", "hsn", "tax invoice"],
    "resume":             ["curriculum vitae", "cv", "work experience", "skills", "objective", "employment"],
    "audit":              ["auditor", "audit report", "balance sheet", "financial statements", "chartered accountant"],
    "legal_notice":       ["legal notice", "demand notice", "plaintiff", "defendant", "advocate", "counsel"],
    "research_paper":     ["abstract", "methodology", "references", "doi", "conclusion", "published in"],
    "license":            ["license", "permit", "issuing authority", "validity", "licensee", "licensed to"],
    "technical_document": ["specification", "standard", "rev.", "revision", "approved by", "technical", "clause"],
    "medical_report":     ["diagnosis", "patient", "prescription", "doctor", "hospital", "treatment"],
}


def keyword_classify(text: str) -> str:
    """
    Count keyword hits per category.
    Returns the category with the most hits.
    Falls back to 'other' if no keywords match.
    """
    text_lower = text.lower()

    scores = {
        category: sum(1 for kw in keywords if kw in text_lower)
        for category, keywords in KEYWORD_MAP.items()
    }

    best_category = max(scores, key=scores.get)

    if scores[best_category] > 0:
        return best_category

    return "other"


# ─────────────────────────────────────────
# MAIN CLASSIFIER
# ─────────────────────────────────────────
@traceable(name="Document Classifier")
def classify_document(text: str) -> str:
    """
    Classify document into one of ALLOWED_CATEGORIES.

    Flow:
    1. Ask LLM with first 3000 chars of text
    2. If LLM returns a valid category → use it
    3. If LLM is unavailable (LLMUnavailableError) → keyword fallback
    4. If LLM returns invalid / errors → keyword fallback
    5. If keywords also fail → return "other"

    Never raises — always returns a valid category string.
    """

    text_preview = text[:3000]

    prompt = f"""
You are an AI document classifier.

Classify the document into EXACTLY ONE category from this list:
{", ".join(ALLOWED_CATEGORIES)}

Rules:
- Return ONLY the category name, nothing else
- No explanation, no punctuation, no quotes
- Use lowercase only

Document:
{text_preview}
"""

    try:
        response = call_llm(prompt)

        # Normalize LLM output
        category = (
            response.strip()
            .lower()
            .replace('"', '')
            .replace("'", "")
            .split()[0]
        )

        if category in ALLOWED_CATEGORIES:
            logger.info(f"✅ LLM classified as: {category}")
            return category

        logger.warning(
            f"⚠️ LLM returned invalid category: '{category}' — keyword fallback"
        )

    except LLMUnavailableError as e:
        # Both Gemini and Ollama are down
        # Fall straight through to keyword classifier
        logger.error(f"❌ LLM unavailable in classifier: {e} — keyword fallback")

    except Exception as e:
        logger.warning(f"⚠️ LLM classification failed: {e} — keyword fallback")

    # Keyword fallback — runs for ALL exception types above
    result = keyword_classify(text)
    logger.info(f"✅ Keyword fallback classified as: {result}")
    return result