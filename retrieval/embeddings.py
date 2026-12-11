"""OpenRouter embeddings for document and query retrieval."""
import math
import os

from dotenv import load_dotenv


MODEL_NAME = "qwen/qwen3-embedding-8b"
EMBEDDING_DIMENSION = 768
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
QUERY_INSTRUCTION = (
    "Given a research question, retrieve relevant passages from academic papers "
    "that answer the question."
)


def initialize_embedding_client():
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OpenRouter API key not found.")
    from openai import OpenAI

    return OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)


def format_query_instruction(query):
    """Format a query using Qwen3's instruction-aware embedding convention."""
    return f"Instruct: {QUERY_INSTRUCTION}\nQuery: {query}"


def generate_embeddings(client, texts, task_type="RETRIEVAL_DOCUMENT"):
    if not texts:
        return []
    if isinstance(texts, str):
        texts = [texts]
    if not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError("All inputs must be non-empty strings.")

    if task_type == "RETRIEVAL_QUERY":
        inputs = [format_query_instruction(text) for text in texts]
    elif task_type == "RETRIEVAL_DOCUMENT":
        inputs = texts
    else:
        raise ValueError(f"Unsupported embedding task type: {task_type}")

    response = client.embeddings.create(
        model=MODEL_NAME,
        input=inputs,
        dimensions=EMBEDDING_DIMENSION,
    )
    data = list(response.data)
    if len(data) != len(texts):
        raise RuntimeError("Embedding count does not match input count.")

    # OpenAI-compatible responses include each item's original input index.
    if all(hasattr(item, "index") for item in data):
        data.sort(key=lambda item: item.index)
    vectors = [list(item.embedding) for item in data]
    if any(len(vector) != EMBEDDING_DIMENSION for vector in vectors):
        raise RuntimeError("Unexpected embedding dimensions.")
    if any(not all(math.isfinite(value) for value in vector) for vector in vectors):
        raise RuntimeError("Embeddings contain non-finite values.")
    return vectors
