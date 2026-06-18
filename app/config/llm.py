from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv

load_dotenv()

gemini_llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",   # better than 2.5 quota-wise
    temperature=0,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)