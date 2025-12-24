#!/usr/bin/env python3
"""Setup script for initializing Pinecone index."""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
from src.vectorstore import get_embedding_service, get_pinecone_client

# Load environment variables
load_dotenv()


def main():
    """Initialize Pinecone index."""
    print("Summit Event Q&A Agent - Pinecone Setup")
    print("=" * 50)

    try:
        # Initialize services
        print("\nInitializing services...")
        embedding_service = get_embedding_service()
        pinecone_client = get_pinecone_client()

        # Get embedding dimension
        dimension = embedding_service.get_dimension()
        print(f"Embedding dimension: {dimension}")

        # Create index
        print(f"\nCreating Pinecone index...")
        pinecone_client.create_index(dimension=dimension)

        print("\n✓ Success! Pinecone index created successfully.")
        print("\nNext steps:")
        print("1. Place your summit data in the data/raw/ directory")
        print("2. Run: python main.py index data/raw/")
        print("3. Start chatting: python main.py chat")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
