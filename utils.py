"""
Shared utility functions for the RAG AI Project.
Centralizes embedding creation and common constants.
"""

import requests
import os
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL = "http://localhost:11434"


def create_embedding(text_list, model="bge-m3", timeout=30):
    """
    Create embeddings for a list of texts using Ollama.
    
    Args:
        text_list: List of strings to embed
        model: Ollama embedding model name (default: bge-m3)
        timeout: Request timeout in seconds
    
    Returns:
        List of embedding vectors
    
    Raises:
        requests.exceptions.RequestException: If Ollama is not running or request fails
    """
    r = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": model, "input": text_list},
        timeout=timeout
    )
    r.raise_for_status()
    return r.json()["embeddings"]


def ollama_inference(prompt, model_name="mistral:7b", stream=False, timeout=60):
    """
    Run inference using a local Ollama model.
    
    Args:
        prompt: The prompt string
        model_name: Ollama model name
        stream: Whether to stream the response
        timeout: Request timeout in seconds
    
    Returns:
        Response dict from Ollama
    """
    r = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": model_name,
            "prompt": prompt,
            "stream": stream
        },
        timeout=timeout
    )
    r.raise_for_status()
    return r.json()
