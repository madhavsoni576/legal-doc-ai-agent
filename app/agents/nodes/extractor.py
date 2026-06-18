# app/agents/nodes/extractor.py

from app.config.llm_router import call_llm, LLMUnavailableError
from app.agents.nodes.schemas import SCHEMAS
import logging
import json
import re
from langsmith import traceable

logger = logging.getLogger(__name__)

@traceable(name="Document Extractor")
def extract_data(text: str, doc_type: str) -> dict:
    """
    Extract structured fields from the document using LLM.

    Uses the schema for this doc_type to tell the LLM exactly
    which fields to return and with which key names.

    Returns:
        dict of extracted fields, or {} if LLM is unavailable / fails.
        Validator will attempt to recover missing fields afterwards.
    """

    schema = SCHEMAS.get(doc_type)

    if not schema:
        logger.warning(f"⚠️ No schema found for doc_type: '{doc_type}'")
        return {}

    # Build empty template so LLM knows exact keys to return
    empty_template = {field: None for field in schema}

    prompt = f"""
You are an AI document extraction system.

Document Type: {doc_type}

Extract EXACTLY these fields from the document.
Use null if a field is not found — do NOT make up values.
Return ONLY valid JSON with exactly these keys.
No explanation. No markdown. No extra keys.

Fields to extract:
{json.dumps(empty_template, indent=2)}

Document:
{text[:4000]}
"""

    try:
        response = call_llm(prompt)

        match = re.search(r"\{.*\}", str(response), re.DOTALL)

        if match:
            extracted = json.loads(match.group())

            # Only keep keys that are in our schema
            cleaned = {
                k: v
                for k, v in extracted.items()
                if k in schema
            }

            logger.info(f"✅ Extracted {len(cleaned)} fields for '{doc_type}'")
            return cleaned

    except LLMUnavailableError as e:
        # Both Gemini and Ollama are down
        # Return empty dict — validator will try regex fixes later
        logger.error(f"❌ LLM unavailable in extractor: {e}")
        return {}

    except json.JSONDecodeError as e:
        logger.warning(f"⚠️ JSON parse error in extraction: {e}")

    except Exception as e:
        logger.warning(f"⚠️ Extraction failed: {e}")

    return {}