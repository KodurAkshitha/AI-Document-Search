from langchain_openai import OpenAIEmbeddings
from app.config import settings


class EmbeddingService:
    """
    Handles OpenAI Embeddings Creation
    """

    def __init__(self):
        self.embedding_model = OpenAIEmbeddings(
            api_key=settings.OPENAI_API_KEY
        )

    def get_embeddings(self):
        """
        Returns OpenAI Embeddings instance
        """

        return self.embedding_model