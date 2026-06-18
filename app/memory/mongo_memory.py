from pymongo import MongoClient
from datetime import datetime

client = MongoClient("mongodb://localhost:27017/")
db = client["legal_ai"]
collection = db["chat_history"]


def save_chat(user_id, query, answer):
    collection.insert_one({
        "user_id": user_id,
        "query": query,
        "answer": answer,
        "timestamp": datetime.utcnow()
    })


def get_history(user_id, limit=5):
    chats = collection.find(
        {"user_id": user_id}
    ).sort("timestamp", -1).limit(limit)

    history = []
    for chat in chats:
        history.append(f"Q: {chat['query']}\nA: {chat['answer']}")

    return "\n".join(history[::-1])