
# app/rag/evaluator.py
# NEW FILE — add this to your project
#
# Call evaluate_answer() inside qa_agent after getting the answer.
# Scores will tell you where your RAG pipeline is weak.

from app.config.llm_router import call_llm
import json
import re


def evaluate_answer(
    query: str,
    context: str,
    answer: str
) -> dict:
    """
    Score the quality of a RAG answer using LLM-as-judge.

    Metrics:
    - faithfulness  (0-1): Is the answer grounded in the context?
                           High = answer only uses what's in the doc
                           Low  = answer adds info not in context (hallucination)

    - relevance     (0-1): Does the answer actually address the question?
                           High = directly answers what was asked
                           Low  = goes off-topic or misses the point

    - completeness  (0-1): Is the answer complete?
                           High = covers all aspects of the question
                           Low  = partial or vague answer

    Parameters:
        query   — the user's original question
        context — the retrieved chunks text (what was fed to LLM)
        answer  — the LLM's generated answer

    Returns:
        {
            "faithfulness":  0.9,
            "relevance":     0.8,
            "completeness":  0.7,
            "overall":       0.8,
            "issues":        "answer is slightly incomplete"
        }
    """

    prompt = f"""
You are an expert evaluator for AI question-answering systems.

Score the quality of the following answer based on the document context.

QUESTION:
{query}

DOCUMENT CONTEXT (what was available to answer from):
{context[:2000]}

ANSWER GIVEN:
{answer[:1000]}

Score each metric from 0.0 to 1.0:

1. faithfulness  — Is every claim in the answer supported by the context?
                   1.0 = fully grounded, 0.0 = completely hallucinated

2. relevance     — Does the answer address the question asked?
                   1.0 = directly on-topic, 0.0 = irrelevant

3. completeness  — Is the answer complete, or is it missing key information?
                   1.0 = fully complete, 0.0 = critical info missing

Return ONLY this JSON. No explanation:
{{
  "faithfulness":  0.0,
  "relevance":     0.0,
  "completeness":  0.0,
  "issues":        "describe any problems found, or say none"
}}
"""

    try:
        response = call_llm(prompt)

        match = re.search(r"\{.*\}", str(response), re.DOTALL)
        if match:
            scores = json.loads(match.group())

            # Validate and clamp scores to [0, 1]
            for key in ["faithfulness", "relevance", "completeness"]:
                if key in scores:
                    scores[key] = max(0.0, min(1.0, float(scores[key])))

            # Add overall score (average of the three)
            scores["overall"] = round(
                (scores.get("faithfulness", 0)
                 + scores.get("relevance", 0)
                 + scores.get("completeness", 0)) / 3,
                2
            )

            print(f"\n📊 Eval scores: {scores}")
            return scores

    except Exception as e:
        print(f"⚠️ Evaluation failed: {e}")

    # Return -1 to signal eval failed — different from a real 0 score
    return {
        "faithfulness":  -1,
        "relevance":     -1,
        "completeness":  -1,
        "overall":       -1,
        "issues":        "evaluation failed"
    }