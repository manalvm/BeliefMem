from .base import AgentConfig, TabularAgent, epsilon_greedy_probs, greedy_action
from .expected_sarsa import ExpectedSarsaAgent
from .q_learning import QLearningAgent
from .random_agent import RandomAgent
from .sarsa import SarsaAgent

AGENTS: dict[str, type[TabularAgent]] = {
    "q_learning": QLearningAgent,
    "sarsa": SarsaAgent,
    "expected_sarsa": ExpectedSarsaAgent,
    "random": RandomAgent,
}


def make_agent(name: str, n_states: int, config: AgentConfig | None = None, seed: int | None = 0) -> TabularAgent:
    if name not in AGENTS:
        raise KeyError(f"unknown algorithm {name!r}; choose from {sorted(AGENTS)}")
    return AGENTS[name](n_states, config, seed)


__all__ = ["AgentConfig", "TabularAgent", "QLearningAgent", "SarsaAgent", "ExpectedSarsaAgent", "RandomAgent",
           "AGENTS", "make_agent", "epsilon_greedy_probs", "greedy_action"]
