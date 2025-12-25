from abc import ABC, abstractmethod
from typing import List, Optional
from dataclasses import dataclass

@dataclass
class Document:
    """Representasi internal sebuah dokumen."""
    id: str
    text: str
    vector: Optional[List[float]] = None

class IEmbeddingService(ABC):
    """Interface untuk layanan pembuatan vektor (embedding)."""
    @abstractmethod
    def embed(self, text: str) -> List[float]:
        pass

class IVectorStore(ABC):
    """Interface untuk penyimpanan vektor."""
    @abstractmethod
    def add_document(self, doc: Document) -> str:
        pass
    
    @abstractmethod
    def search(self, query_vector: List[float], limit: int = 2) -> List[str]:
        pass