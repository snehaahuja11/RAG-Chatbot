from pydantic_settings import BaseSettings, SettingsConfigDict
class Settings(BaseSettings):
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    data_dir: str = "./data"
    chroma_dir: str = "./data/chroma"
    collection_name: str = "pdf_knowledge"
    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 5
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
settings = Settings()
