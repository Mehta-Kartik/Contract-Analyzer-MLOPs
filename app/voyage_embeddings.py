import os
import voyageai
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings
from dotenv import load_dotenv
load_dotenv()

class VoyageEmbeddingFunction(EmbeddingFunction[Documents]):
    def __init__(self, model: str = "voyage-law-2"):
        self.client = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))
        self.model = model

    def __call__(self, input: Documents) -> Embeddings:
        result = self.client.embed(
            input,
            model=self.model,
            input_type="document"
        )
        return result.embeddings

    def embed_query(self, input: Documents) -> Embeddings:
        result = self.client.embed(
            input,
            model=self.model,
            input_type="query"
        )
        return result.embeddings