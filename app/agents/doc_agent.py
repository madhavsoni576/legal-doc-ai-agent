import time
from app.agents.nodes.doc_processor import process_document


start = time.time()

def doc_agent(state):

    text = state.get("text", "")

    result = process_document(text)

    print("\n===== DOC AGENT OUTPUT =====\n")

    print(result)
   

    # IMPORTANT
    # preserve old state
    print(f"⏱️ DOC_AGENT = {time.time()-start:.2f}s")
    return {
    **state,
    **result,
    "document_processed": True
}