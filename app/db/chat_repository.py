from sqlalchemy.orm import Session
from app.db.models import ChatHistory
from app.db.models import ChatHistory



def save_chat(
    db: Session,
    user_id: int,
    document_id: int,
    question: str,
    answer: str
):
    chat = ChatHistory(
        user_id=user_id,
        document_id=document_id,
        question=question,
        answer=answer
    )

    db.add(chat)
    db.commit()
    db.refresh(chat)

    return chat


def get_chat_history(
    db,
    document_id: int
):
    return (
        db.query(ChatHistory)
        .filter(
            ChatHistory.document_id == document_id
        )
        .order_by(
            ChatHistory.created_at.asc()
        )
        .all()
    )

def delete_chat_history(
    db,
    document_id: int
):
    db.query(ChatHistory).filter(
        ChatHistory.document_id == document_id
    ).delete()

    db.commit()