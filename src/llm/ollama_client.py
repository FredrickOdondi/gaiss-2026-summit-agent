"""Ollama LLM client."""

import logging
from typing import Optional
from langchain_ollama import ChatOllama
from config import settings

logger = logging.getLogger(__name__)


class OllamaClient:
    """Client for interacting with Ollama LLM."""

    def __init__(
        self,
        base_url: str = None,
        model: str = None,
        temperature: float = None
    ):
        """Initialize Ollama client.

        Args:
            base_url: Ollama server URL. Defaults to settings.OLLAMA_BASE_URL
            model: Model name. Defaults to settings.OLLAMA_MODEL
            temperature: Temperature for generation. Defaults to settings.OLLAMA_TEMPERATURE
        """
        self.base_url = base_url or settings.OLLAMA_BASE_URL
        self.model_name = model or settings.OLLAMA_MODEL
        self.temperature = temperature if temperature is not None else settings.OLLAMA_TEMPERATURE

        logger.info(f"Initializing Ollama client with model: {self.model_name}")

        try:
            self.llm = ChatOllama(
                base_url=self.base_url,
                model=self.model_name,
                temperature=self.temperature
            )
            logger.info("Successfully initialized Ollama client")
        except Exception as e:
            logger.error(f"Failed to initialize Ollama client: {e}")
            logger.error(f"Make sure Ollama is running at {self.base_url}")
            raise

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate a response from the LLM.

        Args:
            prompt: User prompt
            system_prompt: Optional system prompt

        Returns:
            Generated response text
        """
        try:
            messages = []

            if system_prompt:
                messages.append(("system", system_prompt))

            messages.append(("human", prompt))

            response = self.llm.invoke(messages)
            return response.content

        except Exception as e:
            logger.error(f"Failed to generate response: {e}")
            raise

    def stream(self, prompt: str, system_prompt: Optional[str] = None):
        """Generate a streaming response from the LLM.

        Args:
            prompt: User prompt
            system_prompt: Optional system prompt

        Yields:
            Chunks of generated text
        """
        try:
            messages = []

            if system_prompt:
                messages.append(("system", system_prompt))

            messages.append(("human", prompt))

            for chunk in self.llm.stream(messages):
                yield chunk.content

        except Exception as e:
            logger.error(f"Failed to generate streaming response: {e}")
            raise

    def check_connection(self) -> bool:
        """Check if Ollama is accessible.

        Returns:
            True if connection is successful, False otherwise
        """
        try:
            # Try a simple generation
            self.generate("Hello", system_prompt="You are a helpful assistant.")
            logger.info("Ollama connection check successful")
            return True
        except Exception as e:
            logger.error(f"Ollama connection check failed: {e}")
            return False


# Global Ollama client instance
_ollama_client = None


def get_ollama_client() -> OllamaClient:
    """Get or create the global Ollama client instance.

    Returns:
        OllamaClient instance
    """
    global _ollama_client
    if _ollama_client is None:
        _ollama_client = OllamaClient()
    return _ollama_client
