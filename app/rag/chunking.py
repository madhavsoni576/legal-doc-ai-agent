
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import uuid



# ─────────────────────────────────────────────────────────────────
# CHUNK CONFIG PER DOC TYPE
#
# chunk_size  — max characters per chunk
# chunk_overlap — characters repeated between adjacent chunks
#
# Why different sizes?
# - Invoices/resumes are short and dense → small chunks
# - Tenders/research papers have long clauses → bigger chunks
# - Overlap preserves context at chunk boundaries
# ─────────────────────────────────────────────────────────────────

CHUNK_CONFIG = {
    "agreement":          {"size": 1200, "overlap": 250},
    "tender":             {"size": 1500, "overlap": 300},
    "audit":              {"size": 1200, "overlap": 250},
    "invoice":            {"size": 600,  "overlap": 100},
    "resume":             {"size": 800,  "overlap": 150},
    "research_paper":     {"size": 1500, "overlap": 300},
    "legal_notice":       {"size": 1000, "overlap": 200},
    "license":            {"size": 800,  "overlap": 150},
    "technical_document": {"size": 1500, "overlap": 300},
    "medical_report":     {"size": 800,  "overlap": 150},
    "other":              {"size": 1200, "overlap": 250},
}

# Default — used if doc_type not in CHUNK_CONFIG
DEFAULT_CONFIG = {"size": 1200, "overlap": 250}

def _extract_printed_page(text: str, file_page: int) -> str:
    """
    Reads the printed page number from document text.
    Example: finds "Page 7 of 22" → returns "7"
    Falls back to file page number if not found.
    """
    match = re.search(r"[Pp]age\s+(\d+)\s+of\s+\d+", text)
    if match:
        return match.group(1)
    return str(file_page)


def create_chunks(
    pages_data: list,
    document_id: int,
    doc_type: str = "other"
):
    
    

    """
    Split document pages into overlapping chunks.

    Parameters:
        pages_data — list of dicts: [{"page": 1, "text": "..."}, ...]
        doc_type   — from classify_document(), controls chunk size

    Returns:
        List of LangChain Document objects with metadata:
        {chunk_id, page, chunk_index, doc_type, total_chunks_in_page}
    """

    # Pick chunk config for this doc type
    config = CHUNK_CONFIG.get(doc_type, DEFAULT_CONFIG)

    print(f"\n📦 Chunking config for '{doc_type}': "
          f"size={config['size']}, overlap={config['overlap']}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config["size"],
        chunk_overlap=config["overlap"],
        # Split on paragraph → sentence → word → character
        # This preserves semantic units better than fixed char splits
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    docs = []

    for page_data in pages_data:

        page_num = page_data.get("page", 0)
        text = page_data.get("text", "")

        if not text or not text.strip():
            print(f"⚠️ Page {page_num} has no text — skipping")
            continue

        chunks = splitter.split_text(text)

        for i, chunk in enumerate(chunks):

            # Skip empty or very short chunks (likely noise)
            if len(chunk.strip()) < 30:
                continue

            doc = Document(
                page_content=chunk,
                metadata={
                    "chunk_id": str(uuid.uuid4()),
                    "document_id": document_id,
                    "page": page_num,
                    "printed_page": _extract_printed_page(text, page_num),
                    "chunk_index": i,
                    "doc_type": doc_type,
                    "total_chunks_in_page": len(chunks)
                }
            )

            docs.append(doc)

    print(f"✅ Total chunks created: {len(docs)}")
    return docs