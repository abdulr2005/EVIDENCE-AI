from langgraph.graph import END, START, StateGraph

from agent.nodes import classify_node, generate_node, retrieve_node
from agent.state import AgentState


def build_graph(
    *,
    embedding_client,
    index,
    chunks,
    predict_fn=None,
    predict_batch_fn=None,
    llm_client,
    model,
    top_k=5,
):
    """Build one retrieval-first research workflow.

    Claim verification is an optional adapter boundary. It runs only when the
    caller explicitly sets intent='claim_verification'; the single or batch
    prediction callable is supplied by the local DeBERTa adapter by default.
    """
    builder = StateGraph(AgentState)

    def retrieve_step(state: AgentState):
        return retrieve_node(
            state,
            client=embedding_client,
            index=index,
            chunks=chunks,
            top_k=top_k,
        )

    def classify_step(state: AgentState):
        return classify_node(
            state,
            predict_fn=predict_fn,
            predict_batch_fn=predict_batch_fn,
        )

    def generate_step(state: AgentState):
        return generate_node(state, llm_client=llm_client, model=model)

    builder.add_node("retrieve", retrieve_step)
    builder.add_node("classify", classify_step)
    builder.add_node("generate", generate_step)
    builder.add_edge(START, "retrieve")
    builder.add_conditional_edges(
        "retrieve",
        lambda state: (
            "classify"
            if state.get("intent") == "claim_verification"
            and (predict_fn is not None or predict_batch_fn is not None)
            else "generate"
        ),
        {"classify": "classify", "generate": "generate"},
    )
    builder.add_edge("classify", "generate")
    builder.add_edge("generate", END)
    return builder.compile()
