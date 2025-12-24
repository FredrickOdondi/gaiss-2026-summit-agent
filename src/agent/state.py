"""Agent state definition for LangGraph."""

from typing import TypedDict, List, Annotated, Optional
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    """State maintained throughout the agent workflow.

    For Phase 1, we keep it simple with just:
    - messages: Conversation history
    - user_query: Current user question
    - retrieved_docs: Documents retrieved from Pinecone
    - final_response: Generated response
    """

    # Conversation
    messages: Annotated[List[BaseMessage], add_messages]

    # Query
    user_query: str

    # Retrieved information
    retrieved_docs: List[dict]

    # Response
    final_response: Optional[str]
