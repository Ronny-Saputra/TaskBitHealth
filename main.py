import time
import logging
from typing import List
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
from qdrant_client import QdrantClient
from config import settings
from domain import IVectorStore, Document
from services import QdrantVectorStore, InMemoryVectorStore, MockEmbeddingService
from workflow import RAGWorkflow

# Setup Logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Modular Learning RAG Demo")

# --- Schemas (Data Transfer Objects) ---
class QuestionRequest(BaseModel):
    question: str

class QuestionResponse(BaseModel):
    question: str
    answer: str
    context_used: List[str]
    latency_sec: float

class DocumentRequest(BaseModel):
    text: str

class DocumentResponse(BaseModel):
    id: str
    status: str

# --- Dependency Injection ---
# Fungsi ini menentukan apakah kita pakai Qdrant atau Memory
def get_vector_store() -> IVectorStore:
    if hasattr(get_vector_store, "_instance"):
        return get_vector_store._instance

    if not settings.FORCE_MEMORY_MODE:
        try:
            client = QdrantClient(settings.QDRANT_URL)
            client.get_collections() # Tes koneksi
            logger.info("✅ Terhubung ke Qdrant.")
            store = QdrantVectorStore(client)
            get_vector_store._instance = store
            return store
        except Exception as e:
            logger.warning(f"⚠️ Qdrant mati ({e}). Pindah ke In-Memory.")

    store = InMemoryVectorStore()
    get_vector_store._instance = store
    return store

def get_rag_service(store: IVectorStore = Depends(get_vector_store)) -> RAGWorkflow:
    embedder = MockEmbeddingService()
    return RAGWorkflow(vector_store=store, embedding_service=embedder)

# --- Routes ---

@app.post("/ask", response_model=QuestionResponse)
def ask_question(req: QuestionRequest, workflow: RAGWorkflow = Depends(get_rag_service)):
    start = time.time()
    try:
        result = workflow.run(req.question)
        return QuestionResponse(
            question=req.question,
            answer=result["answer"],
            context_used=result.get("context", []),
            latency_sec=round(time.time() - start, 3)
        )
    except Exception as e:
        logger.error(f"Error: {e}")
        raise HTTPException(status_code=500, detail="Internal processing error")

@app.post("/add", response_model=DocumentResponse)
def add_document(req: DocumentRequest, store: IVectorStore = Depends(get_vector_store)):
    try:
        # Generate ID & Vector
        doc_id = str(abs(hash(req.text)) % 100000)
        embedder = MockEmbeddingService()
        vector = embedder.embed(req.text)
        
        # Simpan
        doc = Document(id=doc_id, text=req.text, vector=vector)
        saved_id = store.add_document(doc)
        
        return DocumentResponse(id=saved_id, status="added")
    except Exception as e:
        logger.error(f"Error adding document: {e}")
        raise HTTPException(status_code=500, detail="Could not save document")

@app.get("/status")
def status(store: IVectorStore = Depends(get_vector_store)):
    mode = "Qdrant" if isinstance(store, QdrantVectorStore) else "In-Memory"
    return {"storage_mode": mode, "status": "healthy"}