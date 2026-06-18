from pydantic import BaseModel


class DocumentResponse(BaseModel):
    id: int
    filename: str
    status: str
    chunk_count: int

    class Config:
        from_attributes = True