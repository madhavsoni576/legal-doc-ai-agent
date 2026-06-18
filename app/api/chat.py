from fastapi import APIRouter
from fastapi import Depends

from app.schemas.chat_schema import ChatRequest
from app.auth.dependencies import get_current_user

from app.rag.retriever import retrieve_docs
from app.agents.qa_agent import qa_agent

from app.db.database import SessionLocal
from app.db.chat_repository import (
    save_chat,
    get_chat_history
)

from fastapi import HTTPException

from app.db.document_repository import (
    get_document_by_id
)



router = APIRouter(
    prefix="/chat",
    tags=["Chat"]
)


@router.post("/")
def chat_with_document(
    request: ChatRequest,
    user_id: int = Depends(get_current_user)
):

    db = SessionLocal()

    try:
        document = get_document_by_id(
            db=db,
            document_id=request.document_id
        )

        if not document:
            raise HTTPException(
                status_code=404,
                detail="Document not found"
            )

        if document.user_id != user_id:
            raise HTTPException(
                status_code=403,
                detail="Access denied"
            )

        docs = retrieve_docs(
            query=request.question,
            document_id=request.document_id,
        )

        context = "\n\n".join(
            [doc.page_content for doc in docs]
        )

        state = {
            "query": request.question,
            "document_id": request.document_id,
            "context": context,
            "context_docs": docs,
            "chat_history": [],
        }

        result = qa_agent(state)

        save_chat(
            db=db,
            user_id=user_id,
            document_id=request.document_id,
            question=request.question,
            answer=result["answer"]
        )

        return {
            "answer": result["answer"],
            "sources": result.get("sources", [])
        }

    finally:
        db.close()



@router.get("/history/{document_id}")
def chat_history(
    document_id: int,
    user_id: int = Depends(get_current_user)
):
    db = SessionLocal()

    try:
        document = get_document_by_id(
            db=db,
            document_id=document_id
        )

        if not document:
            raise HTTPException(
                status_code=404,
                detail="Document not found"
            )

        if document.user_id != user_id:
            raise HTTPException(
                status_code=403,
                detail="Access denied"
            )

        chats = get_chat_history(
            db=db,
            document_id=document_id
        )

        return [
            {
                "id": chat.id,
                "question": chat.question,
                "answer": chat.answer,
                "created_at": chat.created_at
            }
            for chat in chats
        ]

    finally:
        db.close()