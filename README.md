# Summit Event Q&A Agent

An intelligent AI agent built with LangGraph, Pinecone, and Ollama for answering questions about summit events. The agent uses a vector database knowledge base to provide accurate, context-aware responses about sessions, speakers, schedules, and more.

## Features

- **Phase 1 (Current)**: Basic Q&A functionality with Pinecone knowledge base
- **Multi-format Data Support**: Load data from JSON, CSV, Excel, and YAML files
- **Semantic Search**: Powered by sentence-transformers embeddings
- **Local LLM**: Uses Ollama for privacy and cost-effectiveness
- **Interactive CLI**: Beautiful command-line interface with rich formatting

## Technology Stack

- **LangGraph**: Agent orchestration and workflow management
- **Pinecone**: Vector database for knowledge base (serverless)
- **Ollama**: Local LLM (llama3.1:8b or similar models)
- **Sentence Transformers**: Text embeddings (all-MiniLM-L6-v2)
- **Rich & Click**: Beautiful CLI interface

## Prerequisites

1. **Python 3.8+**
2. **Pinecone Account**: Sign up at [pinecone.io](https://www.pinecone.io/)
3. **Ollama**: Install from [ollama.ai](https://ollama.ai/)
   - After installing, pull a model: `ollama pull llama3.1:8b`

## Installation

### 1. Clone or navigate to the project directory

```bash
cd "Agent SDK"
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

Create a `.env` file in the project root:

```bash
cp .env.example .env
```

Edit `.env` and add your Pinecone API key:

```env
# Pinecone Configuration
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=summit-events

# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b
OLLAMA_TEMPERATURE=0.7

# Embedding Configuration
EMBEDDING_MODEL=all-MiniLM-L6-v2

# Logging
LOG_LEVEL=INFO
```

### 5. Verify Ollama is running

```bash
# Start Ollama (if not already running)
ollama serve

# In another terminal, verify the model is available
ollama list
```

## Quick Start

### Step 1: Initialize Pinecone Index

```bash
python main.py setup
```

This creates the Pinecone index with the correct dimensions for your embedding model.

### Step 2: Index Your Summit Data

Place your summit data files in the `data/raw/` directory. Supported formats:
- JSON (`.json`)
- CSV (`.csv`)
- Excel (`.xlsx`, `.xls`)
- YAML (`.yaml`, `.yml`)

#### Expected Data Format

Your data should contain session and/or speaker information. The parser is flexible and handles various field names. Here's a recommended structure:

**For Sessions:**
```json
{
  "sessions": [
    {
      "title": "Building AI Agents with LangGraph",
      "description": "Learn how to build stateful AI agents...",
      "speaker": "John Doe",
      "track": "AI/ML",
      "date": "2024-03-15",
      "start_time": "14:00",
      "end_time": "15:00",
      "room": "Hall A",
      "level": "intermediate",
      "type": "workshop"
    }
  ]
}
```

**For Speakers:**
```json
{
  "speakers": [
    {
      "name": "John Doe",
      "bio": "John is a senior AI engineer...",
      "company": "Tech Corp",
      "title": "Senior AI Engineer"
    }
  ]
}
```

#### Index the data:

```bash
# Index a single file
python main.py index data/raw/summit_data.json

# Index all files in a directory
python main.py index data/raw/
```

### Step 3: Start Chatting

```bash
python main.py chat
```

## Usage Examples

### Interactive Chat Session

```
$ python main.py chat

┌─────────────────────────────────────────────────────┐
│ Summit Event Q&A Agent                              │
│                                                     │
│ Ask me about sessions, speakers, schedules, or get │
│ recommendations!                                    │
│ Type 'exit', 'quit', or 'bye' to end the           │
│ conversation.                                       │
└─────────────────────────────────────────────────────┘

You: What sessions are about AI and machine learning?

Agent: Based on the summit schedule, here are the sessions about AI and machine learning:

1. "Building AI Agents with LangGraph" - John Doe will present a workshop...
2. "Advanced ML Model Deployment" - Jane Smith discusses...
3. "Introduction to Deep Learning" - Perfect for beginners...

[Table showing session details: time, speaker, track, room]

You: Tell me more about the first session

Agent: The "Building AI Agents with LangGraph" session is a hands-on workshop...

You: exit

Goodbye!
```

### Sample Queries

- "What sessions are about AI?"
- "Tell me about the keynote speaker"
- "What's the schedule for March 15th?"
- "Who is speaking about cloud infrastructure?"
- "What sessions are happening at 2pm?"
- "Tell me about Jane Smith"
- "What workshops are available?"

## Project Structure

```
Agent SDK/
├── config/
│   ├── __init__.py
│   ├── settings.py              # Configuration management
│   └── prompts.py               # LLM prompts
├── data/
│   ├── raw/                     # Your summit data files
│   └── processed/               # Processed data (auto-generated)
├── src/
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── graph.py            # LangGraph workflow
│   │   ├── state.py            # Agent state definition
│   │   └── nodes.py            # Agent node implementations
│   ├── vectorstore/
│   │   ├── __init__.py
│   │   ├── pinecone_client.py  # Pinecone operations
│   │   └── embeddings.py       # Embedding generation
│   ├── data_processing/
│   │   ├── __init__.py
│   │   ├── loader.py           # Multi-format data loading
│   │   ├── parser.py           # Data normalization
│   │   └── indexer.py          # Pinecone indexing
│   ├── llm/
│   │   ├── __init__.py
│   │   └── ollama_client.py    # Ollama integration
│   └── cli/
│       ├── __init__.py
│       └── interface.py         # CLI interface
├── scripts/
│   ├── setup_pinecone.py       # Index initialization script
│   └── index_data.py           # Data indexing script
├── main.py                      # CLI entry point
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment template
├── .gitignore                  # Git ignore rules
└── README.md                    # This file
```

## CLI Commands

### Setup

```bash
python main.py setup
```

Initialize the Pinecone index (run once before indexing data).

### Index Data

```bash
python main.py index <path>
```

Index summit data from a file or directory into Pinecone.

### Chat

```bash
python main.py chat
```

Start an interactive Q&A session with the agent.

### Help

```bash
python main.py --help
```

Show all available commands and options.

## Troubleshooting

### Ollama Connection Issues

**Error**: "Cannot connect to Ollama"

**Solution**:
```bash
# Check if Ollama is running
curl http://localhost:11434

# Start Ollama
ollama serve

# Verify model is available
ollama list

# Pull the model if needed
ollama pull llama3.1:8b
```

### Pinecone Index Issues

**Error**: "Index does not exist"

**Solution**:
```bash
# Run setup to create the index
python main.py setup
```

**Error**: "Failed to connect to Pinecone"

**Solution**:
- Verify your API key in `.env` is correct
- Check your internet connection
- Verify your Pinecone account is active

### Import Errors

**Error**: "ModuleNotFoundError"

**Solution**:
```bash
# Make sure virtual environment is activated
source venv/bin/activate

# Reinstall dependencies
pip install -r requirements.txt
```

### Data Indexing Issues

**Error**: "No valid data to index"

**Solution**:
- Check that your data files are in supported formats (JSON, CSV, Excel, YAML)
- Verify the data structure matches expected format
- Check logs for specific parsing errors

## Future Enhancements (Phases 2-5)

- **Phase 2**: Session/speaker lookup with advanced filtering
- **Phase 3**: Schedule queries (time-based searches)
- **Phase 4**: Personalized session recommendations
- **Phase 5**: Multi-turn conversations with context retention

## Configuration

### Changing the Ollama Model

Edit `.env`:
```env
OLLAMA_MODEL=mistral:7b  # or any other model
```

Available models: llama3.1:8b, mistral:7b, mixtral:8x7b, etc.
Pull models with: `ollama pull <model-name>`

### Changing the Embedding Model

Edit `.env`:
```env
EMBEDDING_MODEL=all-mpnet-base-v2  # Higher quality, larger
```

Note: Changing the embedding model requires re-creating the Pinecone index with the new dimensions.

## Development

### Running Tests

```bash
pytest tests/
```

### Logging

Adjust log level in `.env`:
```env
LOG_LEVEL=DEBUG  # or INFO, WARNING, ERROR
```

## License

This project is provided as-is for educational and development purposes.

## Support

For issues or questions:
1. Check the Troubleshooting section
2. Review Pinecone documentation: https://docs.pinecone.io/
3. Review LangGraph documentation: https://langchain-ai.github.io/langgraph/
4. Review Ollama documentation: https://ollama.ai/

## Acknowledgments

- LangGraph for agent orchestration
- Pinecone for vector database
- Ollama for local LLM
- Sentence Transformers for embeddings
