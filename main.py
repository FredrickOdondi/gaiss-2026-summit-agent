#!/usr/bin/env python3
"""Summit Event Q&A Agent - Main entry point."""

import click
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


@click.group()
@click.version_option(version="1.0.0")
def cli():
    """Summit Event Q&A Agent

    An AI agent powered by LangGraph, Pinecone, and Ollama
    for answering questions about summit events.
    """
    pass


@cli.command()
def chat():
    """Start interactive chat session with the agent."""
    from src.cli import chat_command
    chat_command()


@cli.command()
@click.argument('data_path', type=click.Path(exists=True))
def index(data_path):
    """Index summit data into Pinecone.

    DATA_PATH: Path to data file (JSON, CSV, Excel, YAML) or directory containing data files
    """
    from src.cli import index_command
    index_command(data_path)


@cli.command()
def setup():
    """Initialize Pinecone index (run this once before indexing data)."""
    from src.cli import setup_command
    setup_command()


if __name__ == '__main__':
    cli()
