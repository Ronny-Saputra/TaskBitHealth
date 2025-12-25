from typing import Dict, Any
from langgraph.graph import StateGraph, END

from domain import IVectorStore, IEmbeddingService
from services import InMemoryVectorStore

class RAGWorkflow:
    def __init__(self, vector_store: IVectorStore, embedding_service: IEmbeddingService):
        self.vector_store = vector_store
        self.embedder = embedding_service
        self.app = self._build_graph()

    def _retrieve(self, state: Dict):
        query = state["question"]
        embedding = self.embedder.embed(query)
        docs = self.vector_store.search(embedding)
        
        # Logika fallback khusus in-memory (mempertahankan perilaku asli)
        if not docs and isinstance(self.vector_store, InMemoryVectorStore) and self.vector_store._storage:
             docs = [self.vector_store._storage[0].text]
             
        state["context"] = docs
        return state

    def _answer(self, state: Dict):
        ctx = state.get("context", [])
        answer = f"I found this: '{ctx[0][:100]}...'" if ctx else "Sorry, I don't know."
        state["answer"] = answer
        return state

    def _build_graph(self):
        workflow = StateGraph(dict)
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("answer", self._answer)
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "answer")
        workflow.add_edge("answer", END)
        return workflow.compile()

    def run(self, question: str) -> Dict[str, Any]:
        return self.app.invoke({"question": question})