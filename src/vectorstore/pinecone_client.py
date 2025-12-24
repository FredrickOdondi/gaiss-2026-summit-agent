"""Pinecone vector database client."""

import logging
from typing import List, Dict, Any, Optional
from pinecone import Pinecone, ServerlessSpec
from config import settings

logger = logging.getLogger(__name__)


class PineconeClient:
    """Client for interacting with Pinecone vector database."""

    def __init__(self, api_key: str = None, index_name: str = None):
        """Initialize Pinecone client.

        Args:
            api_key: Pinecone API key. Defaults to settings.PINECONE_API_KEY
            index_name: Name of the index. Defaults to settings.PINECONE_INDEX_NAME
        """
        self.api_key = api_key or settings.PINECONE_API_KEY
        self.index_name = index_name or settings.PINECONE_INDEX_NAME

        logger.info(f"Initializing Pinecone client for index: {self.index_name}")

        try:
            self.pc = Pinecone(api_key=self.api_key)
            self.index = None
            self._connect_to_index()
        except Exception as e:
            logger.error(f"Failed to initialize Pinecone client: {e}")
            raise

    def _connect_to_index(self):
        """Connect to the Pinecone index."""
        try:
            # Check if index exists
            existing_indexes = self.pc.list_indexes().names()

            if self.index_name in existing_indexes:
                logger.info(f"Connecting to existing index: {self.index_name}")
                self.index = self.pc.Index(self.index_name)
            else:
                logger.warning(f"Index {self.index_name} does not exist. "
                             f"Please run setup_pinecone.py to create it.")
                self.index = None
        except Exception as e:
            logger.error(f"Failed to connect to index: {e}")
            raise

    def create_index(self, dimension: int = 384, metric: str = "cosine"):
        """Create a new Pinecone index.

        Args:
            dimension: Dimension of the embedding vectors
            metric: Distance metric (cosine, euclidean, or dotproduct)
        """
        try:
            logger.info(f"Creating index {self.index_name} with dimension {dimension}")

            self.pc.create_index(
                name=self.index_name,
                dimension=dimension,
                metric=metric,
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )

            logger.info(f"Successfully created index: {self.index_name}")
            self._connect_to_index()
        except Exception as e:
            logger.error(f"Failed to create index: {e}")
            raise

    def upsert(self, vectors: List[Dict[str, Any]], namespace: str = ""):
        """Insert or update vectors in the index.

        Args:
            vectors: List of vector dicts with keys: id, values, metadata
            namespace: Optional namespace for the vectors
        """
        if not self.index:
            raise RuntimeError("Index not connected. Please create the index first.")

        try:
            logger.info(f"Upserting {len(vectors)} vectors to index")
            self.index.upsert(vectors=vectors, namespace=namespace)
            logger.info(f"Successfully upserted {len(vectors)} vectors")
        except Exception as e:
            logger.error(f"Failed to upsert vectors: {e}")
            raise

    def upsert_batch(
        self,
        vectors: List[Dict[str, Any]],
        batch_size: int = 100,
        namespace: str = ""
    ):
        """Upsert vectors in batches.

        Args:
            vectors: List of vector dicts
            batch_size: Number of vectors per batch
            namespace: Optional namespace
        """
        if not self.index:
            raise RuntimeError("Index not connected. Please create the index first.")

        total = len(vectors)
        logger.info(f"Upserting {total} vectors in batches of {batch_size}")

        for i in range(0, total, batch_size):
            batch = vectors[i:i + batch_size]
            try:
                self.index.upsert(vectors=batch, namespace=namespace)
                logger.info(f"Progress: {min(i + batch_size, total)}/{total} vectors upserted")
            except Exception as e:
                logger.error(f"Failed to upsert batch {i // batch_size}: {e}")
                raise

        logger.info(f"Successfully upserted all {total} vectors")

    def query(
        self,
        vector: List[float],
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None,
        namespace: str = "",
        include_metadata: bool = True
    ) -> List[Dict[str, Any]]:
        """Query the index for similar vectors.

        Args:
            vector: Query vector
            top_k: Number of results to return
            filter: Metadata filter dict
            namespace: Optional namespace
            include_metadata: Whether to include metadata in results

        Returns:
            List of matching results with scores and metadata
        """
        if not self.index:
            raise RuntimeError("Index not connected. Please create the index first.")

        try:
            response = self.index.query(
                vector=vector,
                top_k=top_k,
                filter=filter,
                namespace=namespace,
                include_metadata=include_metadata
            )

            return response.matches
        except Exception as e:
            logger.error(f"Failed to query index: {e}")
            raise

    def delete(self, ids: List[str], namespace: str = ""):
        """Delete vectors by IDs.

        Args:
            ids: List of vector IDs to delete
            namespace: Optional namespace
        """
        if not self.index:
            raise RuntimeError("Index not connected. Please create the index first.")

        try:
            logger.info(f"Deleting {len(ids)} vectors")
            self.index.delete(ids=ids, namespace=namespace)
            logger.info(f"Successfully deleted vectors")
        except Exception as e:
            logger.error(f"Failed to delete vectors: {e}")
            raise

    def delete_all(self, namespace: str = ""):
        """Delete all vectors in a namespace.

        Args:
            namespace: Namespace to clear
        """
        if not self.index:
            raise RuntimeError("Index not connected. Please create the index first.")

        try:
            logger.warning(f"Deleting all vectors in namespace: {namespace or 'default'}")
            self.index.delete(delete_all=True, namespace=namespace)
            logger.info("Successfully deleted all vectors")
        except Exception as e:
            logger.error(f"Failed to delete all vectors: {e}")
            raise

    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics.

        Returns:
            Dictionary with index statistics
        """
        if not self.index:
            raise RuntimeError("Index not connected. Please create the index first.")

        try:
            stats = self.index.describe_index_stats()
            return stats
        except Exception as e:
            logger.error(f"Failed to get index stats: {e}")
            raise


# Global Pinecone client instance
_pinecone_client = None


def get_pinecone_client() -> PineconeClient:
    """Get or create the global Pinecone client instance.

    Returns:
        PineconeClient instance
    """
    global _pinecone_client
    if _pinecone_client is None:
        _pinecone_client = PineconeClient()
    return _pinecone_client
