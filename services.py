import random
import logging
from typing import List
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance

from config import settings
from domain import IEmbeddingService, IVectorStore, Document

logger = logging.getLogger(__name__)

class MockEmbeddingService(IEmbeddingService):
    """Layanan embedding palsu untuk demo."""
    def embed(self, text: str) -> List[float]:
        random.seed(abs(hash(text)) % 10000)
        return [random.random() for _ in range(settings.VECTOR_SIZE)]

class InMemoryVectorStore(IVectorStore):
    """Penyimpanan cadangan menggunakan RAM."""
    def __init__(self):
        self._storage: List[Document] = []

    def add_document(self, doc: Document) -> str:
        self._storage.append(doc)
        return str(doc.id)

    def search(self, query_vector: List[float], limit: int = 2) -> List[str]:
        # Fallback sederhana: ambil item teratas karena vektornya palsu
        if not self._storage:
            return []
        return [d.text for d in self._storage[:limit]]

class QdrantVectorStore(IVectorStore):
    """Penyimpanan utama menggunakan Qdrant."""
    def __init__(self, client: QdrantClient):
        self.client = client
        self._ensure_collection()

    def _ensure_collection(self):
        try:
            self.client.recreate_collection(
                collection_name=settings.COLLECTION_NAME,
                vectors_config=VectorParams(size=settings.VECTOR_SIZE, distance=Distance.COSINE)
            )
        except Exception as e:
            logger.error(f"Gagal membuat koleksi Qdrant: {e}")
            raise

    def add_document(self, doc: Document) -> str:
        point = PointStruct(
            id=int(doc.id), 
            vector=doc.vector,
            payload={"text": doc.text}
        )
        self.client.upsert(
            collection_name=settings.COLLECTION_NAME,
            points=[point]
        )
        return str(doc.id)

    def search(self, query_vector: List[float], limit: int = 2) -> List[str]:
        hits = self.client.search(
            collection_name=settings.COLLECTION_NAME,
            query_vector=query_vector,
            limit=limit
        )
        return [hit.payload["text"] for hit in hits]