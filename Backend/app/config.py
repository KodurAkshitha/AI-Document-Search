import os
from dotenv import load_dotenv

# Load variables from .env file
load_dotenv()


class Settings:
    # OpenAI Configuration
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

    # Vector Database Path
    VECTOR_DB_PATH = "vectorstore"

    # Upload Folder
    UPLOAD_FOLDER = "uploads"

    # LLM Model
    OPENAI_MODEL = "gpt-3.5-turbo"

    # Chunking Settings
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200


settings = Settings()