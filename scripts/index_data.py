#!/usr/bin/env python3
"""Script for indexing summit data into Pinecone."""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
from src.data_processing import DataIndexer
from src.vectorstore import get_embedding_service, get_pinecone_client

# Load environment variables
load_dotenv()


def main(data_path: str = None):
    """Index summit data into Pinecone.

    Args:
        data_path: Path to data file or directory. Defaults to data/raw/
    """
    if data_path is None:
        data_path = "data/raw"

    print("Summit Event Q&A Agent - Data Indexing")
    print("=" * 50)
    print(f"Data path: {data_path}\n")

    try:
        # Check if path exists
        path = Path(data_path)
        if not path.exists():
            print(f"✗ Error: Path does not exist: {data_path}")
            sys.exit(1)

        # Initialize services
        print("Initializing services...")
        embedding_service = get_embedding_service()
        pinecone_client = get_pinecone_client()
        indexer = DataIndexer(embedding_service, pinecone_client)

        print("Services initialized!\n")

        # Index data
        print("Loading and indexing data...")
        if path.is_file():
            count = indexer.index_file(str(path))
        else:
            count = indexer.index_directory(str(path))

        print(f"\n✓ Success! Indexed {count} records into Pinecone.")

        # Show index stats
        stats = pinecone_client.get_stats()
        print(f"\nIndex Statistics:")
        print(f"  Total vectors: {stats.total_vector_count}")

        print("\nYou can now start chatting:")
        print("  python main.py chat")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        main()
