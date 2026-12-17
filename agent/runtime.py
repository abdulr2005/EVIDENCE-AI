import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from agent.graph import build_graph
from retrieval.embeddings import initialize_embedding_client
from retrieval.vector_store import load_vector_store


def create_agent(*, predict_fn=None, predict_batch_fn=None):

    project_root = Path(__file__).resolve().parents[1]

    load_dotenv(
        dotenv_path=project_root / ".env",
        override=False
    )

    api_key = os.getenv("OPENROUTER_API_KEY")
    model = os.getenv("OPENROUTER_MODEL")

    if not api_key:
        raise ValueError("OpenRouter API key is missing.")

    if not model:
        raise ValueError("LLM model is not configured.")

    index_path = Path(
        os.getenv(
            "FAISS_INDEX_PATH",
            "artifacts/faiss_qwen_5000"
        )
    )

    if not index_path.is_absolute():
        index_path = project_root / index_path

    embedding_client = initialize_embedding_client()

    llm_client = OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1"
    )

    index, chunks = load_vector_store(index_path)

    top_k = int(os.getenv("RETRIEVAL_TOP_K", "5"))

    if top_k <= 0:
        raise ValueError("RETRIEVAL_TOP_K must be positive.")

    if predict_fn is None and predict_batch_fn is None:
        from ml.deberta_verifier import predict_batch, predict_fn as predict_one

        predict_fn = predict_one
        predict_batch_fn = predict_batch

    agent = build_graph(
        embedding_client=embedding_client,
        index=index,
        chunks=chunks,
        predict_fn=predict_fn,
        predict_batch_fn=predict_batch_fn,
        llm_client=llm_client,
        model=model,
        top_k=top_k
    )

    return agent
