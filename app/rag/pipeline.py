from langchain_google_genai import ChatGoogleGenerativeAI
from app.rag.retriever import get_context
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

def ask_rag(query):
    context = get_context(query)

    prompt = f"""
    You are a document assistant.

    Answer ONLY from the context.

    Context:
    {context}

    Question:
    {query}
    """

    return llm.invoke(prompt)


def summarize_document():
    context = get_context("Summarize document")

    prompt = f"""
    Summarize this document in simple language.

    Context:
    {context}

    Give:
    - what document is about
    - key points
    """

    return llm.invoke(prompt)