import time
from app.agents.nodes.risk_detector import risk_detection

start = time.time()


def risk_agent(state):

    text = state.get("text", "")

    doc_type = state.get("doc_type", "agreement")

    extracted_data = state.get("extracted_data", {})

    print("\n===== RISK AGENT INPUT =====\n")

    print("DOC TYPE:", doc_type)

    print("EXTRACTED DATA:", extracted_data)

    try:

        risk_report = risk_detection(
            text=text,
            doc_type=doc_type,
            extracted_data=extracted_data
        )

        print("\n===== FINAL RISK REPORT =====\n")

        print(risk_report)
        print(f"⏱️ RISK_AGENT = {time.time()-start:.2f}s")


        return {

            **state,

            "risk_report": risk_report
        }

    except Exception as e:

        print("\n❌ RISK AGENT FAILED\n")

        print(e)

        return {

            **state,

            "risk_report": {

                "message": str(e),

                "risk_level": "unknown"
            }
        }