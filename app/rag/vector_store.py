from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from qdrant_client import models
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings


COLLECTION_NAME = "legal_docs"

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

client = QdrantClient(
    url="http://localhost:6333"
)


def _ensure_collection_exists():

    existing = [
        c.name
        for c in client.get_collections().collections
    ]

    if COLLECTION_NAME not in existing:

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=768,
                distance=Distance.COSINE
            )
        )

        print(
            f"✅ Collection '{COLLECTION_NAME}' created"
        )

    else:

        print(
            f"✅ Collection '{COLLECTION_NAME}' already exists"
        )


_ensure_collection_exists()


vectorstore = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION_NAME,
    embedding=embeddings
)


def delete_document_vectors(
    document_id: int
):
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.document_id",
                    match=models.MatchValue(
                        value=document_id
                    )
                )
            ]
        )
    )

    print(
        f"✅ Deleted vectors for document "
        f"{document_id}"
    )