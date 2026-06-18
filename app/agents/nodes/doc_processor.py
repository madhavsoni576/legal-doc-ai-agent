

# app/agents/nodes/doc_processor.py

from app.agents.nodes.extractor import extract_data
from app.agents.nodes.classifier import classify_document
from app.agents.nodes.validator import validate_data


def process_document(text: str) -> dict:
    """
    Full document processing pipeline.

    Flow:
    1. classify_document  → determines doc_type
    2. extract_data       → extracts fields using schema for that doc_type
    3. validate_data      → fixes missing/wrong fields using regex + LLM

    Parameters:
        text — full document text (merged from all pages)

    Returns:
        {
            "doc_type":       "tender",
            "extracted_data": {"project_name": "...", "emd_amount": "..."}
        }
    """

    # ── Step 1: Classify ──────────────────────────────────
    print("\n===== DOC PROCESSOR: CLASSIFYING =====")
    doc_type = classify_document(text)
    print(f"📄 Document type: {doc_type}")

    # ── Step 2: Extract ───────────────────────────────────
    print("\n===== DOC PROCESSOR: EXTRACTING =====")
    data = extract_data(text, doc_type)
    print(f"📊 Extracted fields: {list(data.keys())}")

    # ── Step 3: Validate ─────────────────────────────────
    print("\n===== DOC PROCESSOR: VALIDATING =====")
    # Pass doc_type so validator only runs relevant fixes
    validated = validate_data(data, text, doc_type=doc_type)
    print(f"✅ Validated fields: {list(validated.keys())}")

    return {
        "doc_type":       doc_type,
        "extracted_data": validated
    }