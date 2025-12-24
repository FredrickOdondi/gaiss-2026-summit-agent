"""Data indexer for loading summit data into Pinecone."""

import logging
from typing import List, Dict
from src.vectorstore import EmbeddingService, PineconeClient
from src.data_processing.loader import SummitDataLoader
from src.data_processing.parser import SummitDataParser

logger = logging.getLogger(__name__)


class DataIndexer:
    """Index summit data into Pinecone vector database."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        pinecone_client: PineconeClient
    ):
        """Initialize the data indexer.

        Args:
            embedding_service: Service for generating embeddings
            pinecone_client: Client for Pinecone operations
        """
        self.embedding_service = embedding_service
        self.pinecone_client = pinecone_client
        self.loader = SummitDataLoader()
        self.parser = SummitDataParser()

    def index_file(self, file_path: str, batch_size: int = 100) -> int:
        """Load and index data from a file.

        Args:
            file_path: Path to the data file
            batch_size: Number of records to index per batch

        Returns:
            Number of records indexed
        """
        logger.info(f"Loading data from {file_path}")

        # Load data
        raw_data = self.loader.load(file_path)
        logger.info(f"Loaded {len(raw_data)} records")

        # Parse and index
        return self._parse_and_index(raw_data, batch_size)

    def index_directory(self, dir_path: str, batch_size: int = 100) -> int:
        """Load and index data from all files in a directory.

        Args:
            dir_path: Path to the directory
            batch_size: Number of records to index per batch

        Returns:
            Number of records indexed
        """
        logger.info(f"Loading data from directory {dir_path}")

        # Load data
        raw_data = self.loader.load_directory(dir_path)
        logger.info(f"Loaded {len(raw_data)} records from directory")

        # Parse and index
        return self._parse_and_index(raw_data, batch_size)

    def _parse_and_index(self, raw_data: List[Dict], batch_size: int) -> int:
        """Parse raw data and index into Pinecone.

        Args:
            raw_data: List of raw data dictionaries
            batch_size: Batch size for indexing

        Returns:
            Number of records indexed
        """
        # Parse data
        logger.info("Parsing and normalizing data")
        parsed_data = []

        for item in raw_data:
            # Check if it's a general document (from PDF)
            if item.get("type") == "document":
                # Keep document as-is, just add ID
                parsed = {
                    "id": self.parser._generate_id(item),
                    "type": "document",
                    "title": item.get("title", ""),
                    "description": item.get("description", ""),
                    "source": item.get("source", "")
                }
            # Determine if it's a session or speaker
            elif self._is_session(item):
                parsed = self.parser.parse_session(item)
            else:
                parsed = self.parser.parse_speaker(item)

            if parsed:
                parsed_data.append(parsed)

        logger.info(f"Successfully parsed {len(parsed_data)} records")

        if not parsed_data:
            logger.warning("No valid data to index")
            return 0

        # Generate embeddings
        vectors = self._create_vectors(parsed_data)

        # Index into Pinecone
        logger.info(f"Indexing {len(vectors)} vectors into Pinecone")
        self.pinecone_client.upsert_batch(vectors, batch_size=batch_size)

        logger.info(f"Successfully indexed {len(vectors)} records")
        return len(vectors)

    def _is_session(self, item: Dict) -> bool:
        """Determine if an item is a session or speaker.

        Args:
            item: Data dictionary

        Returns:
            True if session, False if speaker
        """
        # Check for session-specific fields
        session_fields = ["title", "date", "start_time", "end_time", "description"]
        speaker_fields = ["bio"]

        session_score = sum(1 for field in session_fields if field in item)
        speaker_score = sum(1 for field in speaker_fields if field in item)

        # If has 'type' field, use it
        if "type" in item:
            item_type = str(item["type"]).lower()
            if "speaker" in item_type:
                return False
            if "session" in item_type or "talk" in item_type or "workshop" in item_type:
                return True

        # Otherwise, use scoring
        return session_score >= speaker_score

    def _create_vectors(self, data: List[Dict]) -> List[Dict]:
        """Create vector representations for Pinecone.

        Args:
            data: List of parsed data dictionaries

        Returns:
            List of vector dictionaries for Pinecone
        """
        vectors = []

        # Prepare texts for batch embedding
        texts = []
        for item in data:
            if item["type"] == "session":
                # Combine title, description, and speaker for rich semantic search
                text = f"{item['title']}. {item['description']}. Speaker: {item['speaker']}"
            elif item["type"] == "document":
                # For documents (PDFs), use title and description
                text = f"{item['title']}. {item['description']}"
            else:  # speaker
                text = f"{item['name']}. {item['bio']}. Company: {item['company']}"

            texts.append(text)

        logger.info(f"Generating embeddings for {len(texts)} items")
        embeddings = self.embedding_service.embed_batch(texts)

        # Create vector dictionaries
        for item, embedding in zip(data, embeddings):
            # Prepare metadata (remove None values and keep strings)
            metadata = {
                k: v for k, v in item.items()
                if v is not None and v != "" and k != "id"
            }

            # Convert lists to strings for Pinecone metadata
            for key, value in metadata.items():
                if isinstance(value, list):
                    metadata[key] = ", ".join(str(v) for v in value)

            vector = {
                "id": item["id"],
                "values": embedding,
                "metadata": metadata
            }

            vectors.append(vector)

        return vectors
