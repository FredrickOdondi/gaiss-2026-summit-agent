"""Embedding service using Ollama embeddings."""

import logging
from typing import List
import ollama
from config import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating text embeddings using Ollama."""

    def __init__(self, model_name: str = None):
        """Initialize the embedding service.

        Args:
            model_name: Name of the Ollama model to use for embeddings.
                       Defaults to settings.EMBEDDING_MODEL (e.g., 'nomic-embed-text')
        """
        self.model_name = model_name or settings.EMBEDDING_MODEL
        logger.info(f"Using Ollama embedding model: {self.model_name}")

        try:
            # Test connection with a simple embedding
            test_response = ollama.embeddings(model=self.model_name, prompt="test")
            self._dimension = len(test_response['embedding'])
            logger.info(f"Successfully initialized Ollama embeddings (dimension: {self._dimension})")
        except Exception as e:
            logger.error(f"Failed to initialize Ollama embeddings: {e}")
            logger.error(f"Make sure Ollama is running and the model '{self.model_name}' is available")
            logger.error(f"You can pull it with: ollama pull {self.model_name}")
            raise

    def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            List of floats representing the embedding vector
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        try:
            response = ollama.embeddings(
                model=self.model_name,
                prompt=text
            )
            return response['embedding']
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            raise

    def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed
            batch_size: Not used with Ollama, kept for compatibility

        Returns:
            List of embedding vectors
        """
        if not texts:
            return []

        # Filter out empty texts
        valid_texts = [t for t in texts if t and t.strip()]
        if not valid_texts:
            raise ValueError("No valid texts to embed")

        try:
            logger.info(f"Generating embeddings for {len(valid_texts)} texts")
            embeddings = []

            for i, text in enumerate(valid_texts):
                if (i + 1) % 10 == 0:
                    logger.info(f"Progress: {i + 1}/{len(valid_texts)} embeddings generated")

                response = ollama.embeddings(
                    model=self.model_name,
                    prompt=text
                )
                embeddings.append(response['embedding'])

            logger.info(f"Successfully generated {len(embeddings)} embeddings")
            return embeddings
        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {e}")
            raise

    def get_dimension(self) -> int:
        """Get the dimension of the embedding vectors.

        Returns:
            Dimension of embedding vectors
        """
        return self._dimension


# Global embedding service instance
_embedding_service = None


def get_embedding_service() -> EmbeddingService:
    """Get or create the global embedding service instance.

    Returns:
        EmbeddingService instance
    """
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service
