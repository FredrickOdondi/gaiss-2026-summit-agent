"""Node implementations for the LangGraph agent."""

import logging
from typing import Dict, Any
from langchain_core.messages import AIMessage
from src.agent.state import AgentState
from src.vectorstore import get_embedding_service, get_pinecone_client
from src.llm import get_ollama_client
from config.prompts import BASIC_QA_TEMPLATE, SYSTEM_PROMPT

logger = logging.getLogger(__name__)


def retrieval_node(state: AgentState) -> Dict[str, Any]:
    """Retrieve relevant documents from Pinecone.

    Args:
        state: Current agent state

    Returns:
        Updated state with retrieved documents
    """
    logger.info("Retrieval node: Querying Pinecone")

    user_query = state["user_query"]

    try:
        # Get services
        embedding_service = get_embedding_service()
        pinecone_client = get_pinecone_client()

        # Generate query embedding
        logger.info(f"Generating embedding for query: {user_query}")
        query_embedding = embedding_service.embed(user_query)

        # Query Pinecone
        logger.info("Querying Pinecone for relevant documents")
        results = pinecone_client.query(
            vector=query_embedding,
            top_k=5,
            include_metadata=True
        )

        logger.info(f"Retrieved {len(results)} documents from Pinecone")

        return {
            "retrieved_docs": results
        }

    except Exception as e:
        logger.error(f"Retrieval node failed: {e}")
        # Return empty results on error
        return {
            "retrieved_docs": []
        }


def response_generator_node(state: AgentState) -> Dict[str, Any]:
    """Generate response using LLM.

    Args:
        state: Current agent state

    Returns:
        Updated state with final response
    """
    logger.info("Response generator node: Generating response")

    user_query = state["user_query"]
    retrieved_docs = state["retrieved_docs"]

    try:
        # Get Ollama client
        ollama_client = get_ollama_client()

        # Format retrieved context
        if not retrieved_docs:
            context = "No relevant information found in the summit database."
        else:
            context_parts = []
            for i, doc in enumerate(retrieved_docs, 1):
                metadata = doc.metadata

                # Format based on type
                if metadata.get("type") == "session":
                    part = (
                        f"{i}. {metadata.get('title', 'N/A')}\n"
                        f"   Speaker: {metadata.get('speaker', 'N/A')}\n"
                        f"   Time: {metadata.get('start_time', 'N/A')} - {metadata.get('end_time', 'N/A')}\n"
                        f"   Track: {metadata.get('track', 'N/A')}\n"
                        f"   Room: {metadata.get('room', 'N/A')}\n"
                        f"   Description: {metadata.get('description', 'N/A')[:200]}...\n"
                    )
                elif metadata.get("type") == "speaker":
                    part = (
                        f"{i}. {metadata.get('name', 'N/A')}\n"
                        f"   Title: {metadata.get('title', 'N/A')}\n"
                        f"   Company: {metadata.get('company', 'N/A')}\n"
                        f"   Bio: {metadata.get('bio', 'N/A')[:200]}...\n"
                    )
                else:
                    part = f"{i}. {str(metadata)}\n"

                context_parts.append(part)

            context = "\n".join(context_parts)

        # Generate response using template
        prompt = BASIC_QA_TEMPLATE.format(
            query=user_query,
            context=context
        )

        logger.info("Generating response from LLM")
        response = ollama_client.generate(prompt, system_prompt=SYSTEM_PROMPT)

        logger.info("Response generated successfully")

        # Create AI message for conversation history
        ai_message = AIMessage(content=response)

        return {
            "final_response": response,
            "messages": [ai_message]
        }

    except Exception as e:
        logger.error(f"Response generator node failed: {e}")
        error_response = (
            f"I apologize, but I encountered an error while generating a response. "
            f"Please make sure Ollama is running and try again."
        )
        return {
            "final_response": error_response,
            "messages": [AIMessage(content=error_response)]
        }
