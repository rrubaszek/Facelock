import logging

from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

from uuid import uuid4
from config import settings

logging.basicConfig(level=settings.logging_level)
logger = logging.getLogger(__name__)

class QdrantDB: 
    def __init__(self):
        self.client = QdrantClient(host="localhost", port=6333)

   
    def __del__(self):
        self.client.close()
        
    
    def create_collection(self, collection_name: str) -> None:
        if not self.client.collection_exists(collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=512, distance=Distance.COSINE),
            )
            logger.info(f"Collection '{collection_name}' created.")
        else:
            logger.info(f"Collection '{collection_name}' already exists.")

   
    def upsert(self, collection_name: str, vector: list) -> uuid4:
        idx = uuid4()
        self.client.upsert(
            collection_name=collection_name,
            points=[
                PointStruct(
                id=idx,
                vector=vector
            )]
        )
        logger.info(f"Vector upserted with ID: {idx}")
        
        return idx

   
    def search(self, collection_name: str, query_vector: list, top_k: int = 1) -> list:
        hits = self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True
        ).points
        
        return hits
    