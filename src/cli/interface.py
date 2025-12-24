"""CLI interface for the summit Q&A agent."""

import logging
import sys
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from langchain_core.messages import HumanMessage

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

console = Console()


def chat_command():
    """Start interactive chat session with the summit Q&A agent."""
    console.print(Panel.fit(
        "[bold blue]Summit Event Q&A Agent[/bold blue]\n\n"
        "Ask me about sessions, speakers, schedules, or get recommendations!\n"
        "Type 'exit', 'quit', or 'bye' to end the conversation.",
        border_style="blue"
    ))

    try:
        # Import here to handle errors gracefully
        from src.agent import create_agent_graph, AgentState
        from src.llm import get_ollama_client

        # Check Ollama connection
        console.print("\n[yellow]Checking Ollama connection...[/yellow]")
        try:
            ollama_client = get_ollama_client()
            if not ollama_client.check_connection():
                console.print(
                    "[bold red]Error: Cannot connect to Ollama.[/bold red]\n"
                    "Please make sure Ollama is running at http://localhost:11434",
                    style="red"
                )
                return
            console.print("[green]Ollama connection successful![/green]\n")
        except Exception as e:
            console.print(
                f"[bold red]Error connecting to Ollama: {e}[/bold red]\n"
                "Please make sure Ollama is running.",
                style="red"
            )
            return

        # Create agent
        console.print("[yellow]Initializing agent...[/yellow]")
        agent = create_agent_graph()
        console.print("[green]Agent ready![/green]\n")

        # Initialize prompt session with history
        history_file = Path.home() / ".summit_agent_history"
        prompt_session = PromptSession(history=FileHistory(str(history_file)))

        # Chat loop
        while True:
            try:
                # Get user input
                user_input = prompt_session.prompt("\n[bold green]You:[/bold green] ")

                if not user_input or not user_input.strip():
                    continue

                if user_input.lower() in ['exit', 'quit', 'bye', 'q']:
                    console.print("\n[bold blue]Goodbye![/bold blue]", style="blue")
                    break

                # Initialize state
                state: AgentState = {
                    "messages": [HumanMessage(content=user_input)],
                    "user_query": user_input,
                    "retrieved_docs": [],
                    "final_response": None
                }

                # Run agent
                with console.status("[bold yellow]Thinking...[/bold yellow]"):
                    result = agent.invoke(state)

                # Display response
                response = result.get("final_response", "I couldn't generate a response.")
                console.print(f"\n[bold cyan]Agent:[/bold cyan] {response}")

                # Display retrieved sessions if any
                retrieved_docs = result.get("retrieved_docs", [])
                if retrieved_docs:
                    _display_retrieved_docs(retrieved_docs)

            except KeyboardInterrupt:
                console.print("\n\n[bold blue]Goodbye![/bold blue]", style="blue")
                break
            except Exception as e:
                logger.error(f"Error during chat: {e}", exc_info=True)
                console.print(f"\n[bold red]Error: {e}[/bold red]", style="red")

    except Exception as e:
        logger.error(f"Failed to initialize chat: {e}", exc_info=True)
        console.print(f"[bold red]Failed to initialize agent: {e}[/bold red]", style="red")
        sys.exit(1)


def _display_retrieved_docs(docs):
    """Display retrieved documents in a formatted table.

    Args:
        docs: List of retrieved documents
    """
    if not docs:
        return

    # Separate sessions and speakers
    sessions = [d for d in docs if d.metadata.get("type") == "session"]
    speakers = [d for d in docs if d.metadata.get("type") == "speaker"]

    # Display sessions
    if sessions:
        table = Table(title="\nRelevant Sessions", show_header=True, header_style="bold magenta")

        table.add_column("Title", style="cyan", no_wrap=False)
        table.add_column("Speaker", style="green")
        table.add_column("Time", style="yellow")
        table.add_column("Track", style="blue")
        table.add_column("Room", style="magenta")

        for doc in sessions[:5]:  # Show top 5
            meta = doc.metadata
            table.add_row(
                meta.get('title', 'N/A')[:50],
                meta.get('speaker', 'N/A'),
                f"{meta.get('start_time', 'N/A')} - {meta.get('end_time', 'N/A')}",
                meta.get('track', 'N/A'),
                meta.get('room', 'N/A')
            )

        console.print(table)

    # Display speakers
    if speakers:
        table = Table(title="\nRelevant Speakers", show_header=True, header_style="bold magenta")

        table.add_column("Name", style="cyan")
        table.add_column("Title", style="green")
        table.add_column("Company", style="yellow")

        for doc in speakers[:5]:
            meta = doc.metadata
            table.add_row(
                meta.get('name', 'N/A'),
                meta.get('title', 'N/A'),
                meta.get('company', 'N/A')
            )

        console.print(table)


def index_command(data_path: str):
    """Index summit data into Pinecone.

    Args:
        data_path: Path to data file or directory
    """
    console.print(f"\n[bold blue]Indexing data from:[/bold blue] {data_path}\n")

    try:
        from src.data_processing import DataIndexer
        from src.vectorstore import get_embedding_service, get_pinecone_client

        # Initialize services
        with console.status("[bold yellow]Initializing services...[/bold yellow]"):
            embedding_service = get_embedding_service()
            pinecone_client = get_pinecone_client()
            indexer = DataIndexer(embedding_service, pinecone_client)

        console.print("[green]Services initialized![/green]\n")

        # Check if path exists
        path = Path(data_path)
        if not path.exists():
            console.print(f"[bold red]Error: Path does not exist: {data_path}[/bold red]", style="red")
            sys.exit(1)

        # Index data
        with console.status("[bold yellow]Loading and indexing data...[/bold yellow]"):
            if path.is_file():
                count = indexer.index_file(str(path))
            else:
                count = indexer.index_directory(str(path))

        console.print(f"\n[bold green]Success![/bold green] Indexed {count} records into Pinecone.")

        # Show index stats
        stats = pinecone_client.get_stats()
        console.print(f"\n[bold]Index Statistics:[/bold]")
        console.print(f"  Total vectors: {stats.total_vector_count}")

    except Exception as e:
        logger.error(f"Failed to index data: {e}", exc_info=True)
        console.print(f"\n[bold red]Error: {e}[/bold red]", style="red")
        sys.exit(1)


def setup_command():
    """Initialize Pinecone index."""
    console.print("\n[bold blue]Setting up Pinecone index...[/bold blue]\n")

    try:
        from src.vectorstore import get_embedding_service, get_pinecone_client

        # Initialize services
        with console.status("[bold yellow]Initializing services...[/bold yellow]"):
            embedding_service = get_embedding_service()
            pinecone_client = get_pinecone_client()

        # Get embedding dimension
        dimension = embedding_service.get_dimension()
        console.print(f"[yellow]Embedding dimension:[/yellow] {dimension}")

        # Create index
        with console.status(f"[bold yellow]Creating Pinecone index...[/bold yellow]"):
            pinecone_client.create_index(dimension=dimension)

        console.print("\n[bold green]Success![/bold green] Pinecone index created successfully.")
        console.print("\nYou can now index your summit data using:")
        console.print("[cyan]python main.py index <path_to_data>[/cyan]")

    except Exception as e:
        logger.error(f"Failed to setup Pinecone: {e}", exc_info=True)
        console.print(f"\n[bold red]Error: {e}[/bold red]", style="red")
        sys.exit(1)
