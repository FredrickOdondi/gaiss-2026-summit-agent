"""LangGraph workflow definition."""

import logging
from langgraph.graph import StateGraph, END
from src.agent.state import AgentState
from src.agent.nodes import retrieval_node, response_generator_node

logger = logging.getLogger(__name__)


def create_agent_graph():
    """Create and compile the LangGraph agent workflow.

    Returns:
        Compiled LangGraph workflow
    """
    logger.info("Creating agent graph")

    # Create the graph
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("response_generator", response_generator_node)

    # Define the workflow
    # START -> retrieval -> response_generator -> END
    graph.set_entry_point("retrieval")
    graph.add_edge("retrieval", "response_generator")
    graph.add_edge("response_generator", END)

    # Compile the graph
    logger.info("Compiling agent graph")
    compiled_graph = graph.compile()

    logger.info("Agent graph created successfully")
    return compiled_graph
