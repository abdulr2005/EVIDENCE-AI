from agent.state import AgentState

def retrieve_node(state: AgentState) -> AgentState:
    raise NotImplementedError("Retrieval integration is pending.")

def classify_node(state: AgentState) -> AgentState:
    raise NotImplementedError("Connect teammate ML prediction module after model export.")

def generate_node(state: AgentState) -> AgentState:
    raise NotImplementedError("LLM generation integration is pending.")
