from sqlalchemy.orm import Session

from app.db.models import (
    Document,
    DocumentChunk
)


def save_document(
    db: Session,
    filename: str,
    file_hash: str,
    user_id: int = None
):
    document = Document(
        user_id=user_id,
        filename=filename,
        file_hash=file_hash,
        qdrant_collection="legal_docs",
        qdrant_indexed=False,
        chunk_count=0,
        status="uploaded"
    )

    db.add(document)
    db.commit()
    db.refresh(document)

    return document


def get_document_by_hash(
    db: Session,
    file_hash: str
):
    return (
        db.query(Document)
        .filter(Document.file_hash == file_hash)
        .first()
    )


def get_document_by_id(
    db: Session,
    document_id: int
):
    return (
        db.query(Document)
        .filter(Document.id == document_id)
        .first()
    )


# NEW
def update_document_status(
        db: Session,
    document_id: int,
    status: str
):
    document = (
        db.query(Document)
        .filter(Document.id == document_id)
        .first()
    )

    if not document:
        return None

    document.status = status

    db.commit()
    db.refresh(document)

    return document


# NEW
def update_document_indexing(
    db: Session,
    document_id: int,
    chunk_count: int
):
    document = (
        db.query(Document)
        .filter(Document.id == document_id)
        .first()
    )

    if not document:
        return None

    document.qdrant_indexed = True
    document.chunk_count = chunk_count
    document.status = "indexed"

    db.commit()
    db.refresh(document)

    return document


def save_document_chunks(
    db: Session,
    document_id: int,
    chunks: list
):
    chunk_rows = []

    for idx, chunk in enumerate(chunks):
        chunk_rows.append(
            DocumentChunk(
                document_id=document_id,
                page=chunk.metadata.get("page", 0),
                chunk_index=idx,
                chunk_text=chunk.page_content
            )
        )

    db.bulk_save_objects(chunk_rows)
    db.commit()


def get_document_chunks(
    db: Session,
    document_id: int
):
    return (
        db.query(DocumentChunk)
        .filter(
            DocumentChunk.document_id == document_id
        )
        .order_by(
            DocumentChunk.chunk_index
        )
        .all()
    )    


def get_documents_by_user(
    db: Session,
    user_id: int
):
    return (
        db.query(Document)
        .filter(
            Document.user_id == user_id
        )
        .order_by(
            Document.id.desc()
        )
        .all()
    )

def get_document_by_hash(
    db,
    file_hash: str
):
    return (
        db.query(Document)
        .filter(
            Document.file_hash == file_hash
        )
        .first()
    )  

def delete_document(
    db,
    document_id: int
):
    document = (
        db.query(Document)
        .filter(Document.id == document_id)
        .first()
    )

    if document:
        db.delete(document)
        db.commit()


def delete_document_chunks(
    db,
    document_id: int
):
    db.query(DocumentChunk).filter(
        DocumentChunk.document_id == document_id
    ).delete()

    db.commit()
