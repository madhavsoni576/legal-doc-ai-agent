from fastapi import APIRouter
from fastapi import Depends
from fastapi import UploadFile
from fastapi import File
import os
from app.auth.dependencies import get_current_user
from app.db.database import SessionLocal

from app.db.document_repository import (
    save_document,
    get_documents_by_user
)

from app.utils.file_hash import generate_file_hash
from app.utils.pdf_loader import load_document
from app.rag.retriever import build_rag

from app.db.document_repository import (
    save_document,
    update_document_status,
    update_document_indexing
)


router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)


@router.get("/")
def get_documents(
    user_id: int = Depends(
        get_current_user
    )
):
    return {
        "message": "Documents API Working",
        "user_id": user_id
    }



@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    user_id: int = Depends(get_current_user)
):
    
    db = SessionLocal()


    try:
        upload_dir = "storage/uploads"
        os.makedirs(upload_dir, exist_ok=True)

        file_path = os.path.join(
            upload_dir,
            file.filename
        )

        contents = await file.read()

        # Generate SHA256 hash
        file_hash = generate_file_hash(contents)

        # Save file locally
        with open(file_path, "wb") as f:
            f.write(contents)

        # Save metadata in PostgreSQL
        document = save_document(
            db=db,
            user_id=user_id,
            filename=file.filename,
            file_hash=file_hash
        )
        
        update_document_status(
        db=db,
        document_id=document.id,
        status="processing"
    )
        
        pages_data = load_document(file_path)
        result = build_rag(
           pages_data=pages_data,
           document_id=document.id,
           doc_type="other"
   )

        update_document_indexing(
           db=db,
           document_id=document.id,
           chunk_count=result["chunk_count"]
    )


        return {
           "document_id": document.id,
           "filename": document.filename,
           "status": document.status,
           "user_id": user_id
           }
    
    finally: 
     db.close()


@router.get("/my-documents")
def my_documents(
   user_id: int = Depends(get_current_user)
   ):

   db = SessionLocal()

   try:
      documents = get_documents_by_user(
        db=db,
        user_id= user_id
      )

      return [
        {
            "document_id": doc.id,
            "filename": doc.filename,
            "status": doc.status,
            "chunk_count": doc.chunk_count,
            "uploaded_at": doc.uploaded_at
         }

         for doc in documents
      ]
   
   finally:
        db.close()

