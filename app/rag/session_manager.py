# app/rag/session_manager.py — add Qdrant cleanup

from typing import Dict, Any
from threading import Lock
import time
import logging

logger = logging.getLogger(__name__)


class SessionManager:
    """
    Thread-safe in-memory session manager.
    Stores BM25 index + chunk list per thread_id.
    Also deletes Qdrant vectors when a session expires.
    """

    def __init__(self):
        self.sessions: Dict[str, Dict[str, Any]] = {}
        self.lock = Lock()

    def set_session(self, thread_id: str, data: Dict[str, Any]):
        with self.lock:
            self.sessions[thread_id] = {
                **data,
                "updated_at": time.time()
            }

    def get_session(self, thread_id: str):
        with self.lock:
            return self.sessions.get(thread_id)

    def delete_session(self, thread_id: str):
        """
        Delete session from memory AND remove its vectors from Qdrant.
        Call this when a user resets or their session expires.
        """
        with self.lock:
            if thread_id in self.sessions:
                del self.sessions[thread_id]

        # Delete vectors from Qdrant for this thread_id
        # This prevents unbounded Qdrant growth across many uploads
        self._delete_qdrant_vectors(thread_id)

    def _delete_qdrant_vectors(self, thread_id: str):
        """Remove all Qdrant points belonging to this thread_id."""
        try:
            from app.rag.vector_store import client, COLLECTION_NAME
            from qdrant_client import models

            client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="thread_id",
                                match=models.MatchValue(value=thread_id)
                            )
                        ]
                    )
                )
            )
            logger.info(f"🗑️ Deleted Qdrant vectors for thread {thread_id[:8]}")

        except Exception as e:
            logger.warning(f"⚠️ Failed to delete Qdrant vectors for {thread_id[:8]}: {e}")

    def cleanup_expired(self, max_age_seconds: int = 3600) -> list:
        """
        Remove sessions older than max_age_seconds.
        Also cleans up their Qdrant vectors.
        """
        now = time.time()
        expired = []

        with self.lock:
            expired = [
                tid for tid, data in self.sessions.items()
                if now - data["updated_at"] > max_age_seconds
            ]

        # Delete outside the lock — Qdrant call can be slow
        for tid in expired:
            self.delete_session(tid)
            logger.info(f"🧹 Expired session cleaned: {tid[:8]}")

        return expired


session_manager = SessionManager()