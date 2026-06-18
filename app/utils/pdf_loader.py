

import fitz           # PyMuPDF — native PDF text extraction
import pytesseract    # OCR fallback for scanned pages
import re

from PIL import Image
from pdf2image import convert_from_path


# ─────────────────────────────────────────
# TESSERACT PATH (Windows)
# Change this if Tesseract is installed elsewhere
# ─────────────────────────────────────────
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# ─────────────────────────────────────────
# CLEAN TEXT
# ─────────────────────────────────────────

def clean_text(text: str) -> str:
    """Remove extra whitespace and normalize."""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ─────────────────────────────────────────
# PAGE QUALITY CHECK
#
# Returns True if the text is bad and needs OCR.
# Checks for:
# - Too short (less than 50 chars)
# - Too few real words (less than 10 words)
# - High garbage character ratio
# - High non-ASCII ratio (garbled encoding)
# ─────────────────────────────────────────

def is_page_bad(text: str) -> bool:

    if not text or len(text.strip()) < 50:
        return True

    words = text.split()
    if len(words) < 10:
        return True

    # Garbage character ratio — pipes, underscores, tildes
    garbage_count = sum(1 for c in text if c in "|_~^{}[]")
    if garbage_count / max(len(text), 1) > 0.05:
        return True

    # High non-ASCII ratio — sign of garbled font encoding
    non_ascii = sum(1 for c in text if ord(c) > 127)
    if non_ascii / max(len(text), 1) > 0.30:
        return True

    return False


# ─────────────────────────────────────────
# OCR ONE PAGE
# ─────────────────────────────────────────

def ocr_page(image: Image.Image) -> str:
    """
    Run Tesseract OCR on a PIL image.
    Config:
    --oem 3  = use LSTM neural net engine (best accuracy)
    --psm 4  = assume single column of text (good for legal docs)
    """
    text = pytesseract.image_to_string(
        image,
        config="--oem 3 --psm 4"
    )
    return clean_text(text)


# ─────────────────────────────────────────
# LOAD PDF
# ─────────────────────────────────────────

def load_pdf(file_path: str) -> list:
    """
    Extract text from a PDF file, page by page.

    For each page:
    1. Try native extraction with PyMuPDF (fast, accurate)
    2. If text quality is poor → fall back to Tesseract OCR

    Returns:
        [{"page": 1, "text": "..."}, {"page": 2, "text": "..."}, ...]
    """

    pages_data = []

    try:
        pdf    = fitz.open(file_path)
        images = convert_from_path(file_path)
    except Exception as e:
        print(f"❌ Failed to open PDF: {e}")
        return []

    total_pages = len(pdf)
    print(f"📄 PDF has {total_pages} pages")

    for i, page in enumerate(pdf):

        page_num = i + 1
        print(f"\nProcessing page {page_num}/{total_pages}")

        # Try native extraction
        text = page.get_text()
        text = clean_text(text)

        if is_page_bad(text):
            print(f"  ⚠️ Poor quality text — running OCR")
            if i < len(images):
                text = ocr_page(images[i])
                print(f"  ✅ OCR complete ({len(text)} chars)")
            else:
                print(f"  ❌ No image available for OCR on page {page_num}")
                text = ""
        else:
            print(f"  ✅ Good native text ({len(text)} chars)")

        # Only add page if it has content
        if text.strip():
            pages_data.append({
                "page": page_num,
                "text": text
            })

    pdf.close()

    print(f"\n✅ Loaded {len(pages_data)} pages with content")
    return pages_data


# ─────────────────────────────────────────
# LOAD TXT
# ─────────────────────────────────────────

def load_txt(file_path: str) -> list:
    """
    Load a plain text file.
    Returns same format as load_pdf for consistency.
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = clean_text(f.read())

        # Return as single "page" to match PDF format
        return [{"page": 1, "text": content}]

    except Exception as e:
        print(f"❌ Failed to load TXT: {e}")
        return []


# ─────────────────────────────────────────
# UNIVERSAL DOCUMENT LOADER
# ─────────────────────────────────────────

def load_document(file_path: str) -> list:
    """
    Load any supported document type.

    Supported: .pdf, .txt
    Always returns: [{"page": N, "text": "..."}, ...]

    Raises Exception for unsupported file types.
    """

    ext = file_path.lower()

    if ext.endswith(".pdf"):
        return load_pdf(file_path)

    elif ext.endswith(".txt"):
        return load_txt(file_path)

    else:
        raise Exception(
            f"Unsupported file type: {file_path}. "
            f"Supported types: .pdf, .txt"
        )