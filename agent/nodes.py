"""Agent graph nodes will be implemented here."""

from agent.state import AgentState


def retrieve_node(state: AgentState) -> AgentState:
    """Retrieve relevant evidence for the input claim (implementation pending)."""
    raise NotImplementedError("Connect the retrieval pipeline in the next milestone.")


def classify_node(state: AgentState) -> AgentState:
    """Classify claim-evidence pairs using the teammate's ML model (pending)."""
    raise NotImplementedError("The ML prediction adapter will be connected after baseline export.")


def generate_node(state: AgentState) -> AgentState:
    """Generate a grounded response with source references (pending)."""
    raise NotImplementedError("Connect the configured LLM after retrieval and classification.")
