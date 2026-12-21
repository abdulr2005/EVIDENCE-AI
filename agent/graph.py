from langgraph.graph import END, START, StateGraph

from agent.nodes import (
    classify_node,
    external_retrieve_node,
    generate_node,
    plan_node,
    retrieve_node,
)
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
    plan_query_fn=None,
    external_search_fn=None,
):
    """Build one retrieval-first research workflow.

    Claim verification is an optional adapter boundary. It runs only when the
    caller explicitly sets intent='claim_verification'; the single or batch
    prediction callable is supplied by the local DeBERTa adapter by default.

    Query planning and external scholarly search are optional adapter
    boundaries as well. When their callables are not supplied the graph keeps
    the original retrieve -> (classify) -> generate path unchanged. External
    search also requires ``use_external_search=True`` in the invocation state
    so it is an explicit per-request opt-in.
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

    if plan_query_fn is not None:
        def plan_step(state: AgentState):
            return plan_node(state, plan_fn=plan_query_fn)

        builder.add_node("plan", plan_step)
        builder.add_edge(START, "plan")
        builder.add_edge("plan", "retrieve")
    else:
        builder.add_edge(START, "retrieve")

    def wants_classification(state: AgentState) -> bool:
        return (
            state.get("intent") == "claim_verification"
            and (predict_fn is not None or predict_batch_fn is not None)
        )

    if external_search_fn is not None:
        def external_step(state: AgentState):
            return external_retrieve_node(state, search_fn=external_search_fn)

        builder.add_node("external_search", external_step)

        def after_retrieve(state: AgentState) -> str:
            if state.get("use_external_search"):
                return "external_search"
            return "classify" if wants_classification(state) else "generate"

        builder.add_conditional_edges(
            "retrieve",
            after_retrieve,
            {
                "external_search": "external_search",
                "classify": "classify",
                "generate": "generate",
            },
        )

        def after_external(state: AgentState) -> str:
            return "classify" if wants_classification(state) else "generate"

        builder.add_conditional_edges(
            "external_search",
            after_external,
            {"classify": "classify", "generate": "generate"},
        )
    else:
        builder.add_conditional_edges(
            "retrieve",
            lambda state: (
                "classify"
                if wants_classification(state)
                else "generate"
            ),
            {"classify": "classify", "generate": "generate"},
        )

    builder.add_edge("classify", "generate")
    builder.add_edge("generate", END)
    return builder.compile()
