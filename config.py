import os

class Settings:
    QDRANT_URL: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    VECTOR_SIZE: int = 128
    COLLECTION_NAME: str = "demo_collection"
    # Ubah ke True jika ingin memaksa mode memori tanpa cek Qdrant
    FORCE_MEMORY_MODE: bool = False 

settings = Settings()