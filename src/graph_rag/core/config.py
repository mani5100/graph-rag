import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    pdf_dir: str = os.getenv("PDF_DIR", "./temp")
    ollama_url: str = os.getenv("OLLAMA_URL")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3")
    neo4j_uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user: str = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "your_password")


settings = Settings()