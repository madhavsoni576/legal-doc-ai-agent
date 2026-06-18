from app.rag.pipeline import ask_rag
from app.utils.pdf_loader import load_document
from app.agents.nodes.doc_processor import process_document
from app.rag.retriever import build_rag
from app.agents.nodes.risk_detector import risk_detection
from app.agents.nodes.evaluator import qa_with_evaluation

file_path = "app/data/sample.pdf"

text = load_document(file_path)

# STEP 1 → classification + extraction
doc_info = process_document(text)
doc_type = doc_info["type"]

print("\n📄 Document Type:", doc_info["type"])
print("\n📊 Extracted Data:", doc_info["data"])

# 🔥 ADD THIS
risk = risk_detection(text, doc_type)

print("\n⚠️ Risk Report:")
print(risk)

# STEP 3 → build RAG
build_rag(text)

# Step 4: chat
while True:
    query = input("Ask: ")

    if query == "exit":
        break

    answer = qa_with_evaluation(query, doc_type)
    print("\nAnswer:", answer)