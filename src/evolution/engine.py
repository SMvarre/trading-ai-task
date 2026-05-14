import time
import logging
from typing import List, Dict, Tuple
from dataclasses import dataclass
from ..agents.base import TradingAgent

logger = logging.getLogger(__name__)


@dataclass
class EvolutionConfig:
    population_size: int = 100
    kill_threshold: int = 50
    reproduce_count: int = 10
    offspring_per_parent: int = 4
    weights: Dict[str, float] = None

    def __post_init__(self):
        if self.weights is None:
            self.weights = {
                "sharpe": 0.40,
                "profit": 0.25,
                "drawdown": 0.20,
                "winrate": 0.15
            }


class EvolutionEngine:
    def __init__(self, config: EvolutionConfig):
        self.config = config
        self.generation = 0
        self.last_evolution_time = time.time()
        self.evolution_history = []

    def should_evolve(self, interval_hours: int = 24) -> bool:
        elapsed = time.time() - self.last_evolution_time
        return elapsed >= (interval_hours * 3600)

    def rank_agents(self, agents: List[TradingAgent]) -> List[Tuple[TradingAgent, float]]:
        scored_agents = []

        for agent in agents:
            if not agent.is_active:
                continue

            score = self._calculate_fitness(agent)
            scored_agents.append((agent, score))

        scored_agents.sort(key=lambda x: x[1], reverse=True)
        return scored_agents

    def _calculate_fitness(self, agent: TradingAgent) -> float:
        m = agent.metrics
        weights = self.config.weights

        sharpe_score = max(0, m.sharpe_ratio) * weights["sharpe"]
        profit_score = max(0, m.profit_pct) * weights["profit"]
        drawdown_score = (1 - min(1, abs(m.max_drawdown))) * weights["drawdown"]
        winrate_score = m.win_rate * weights["winrate"]

        return sharpe_score + profit_score + drawdown_score + winrate_score

    def evolve(self, agents: List[TradingAgent]) -> List[TradingAgent]:
        logger.info(f"Starting evolution for generation {self.generation}")

        ranked = self.rank_agents(agents)

        survivors = [agent for agent, score in ranked[:self.config.population_size - self.config.reproduce_count * self.config.offspring_per_parent]]
        top_agents = [agent for agent, score in ranked[:self.config.reproduce_count]]

        logger.info(f"Top {self.config.reproduce_count} agents selected for reproduction")

        offspring = []
        for parent in top_agents:
            for _ in range(self.config.offspring_per_parent):
                from ..agents.factory import AgentFactory
                child = AgentFactory.create_from_parent(parent)
                offspring.append(child)

        new_population = survivors + offspring

        while len(new_population) < self.config.population_size:
            from ..agents.factory import AgentFactory
            new_population.append(AgentFactory.create_random_agent())

        self.generation += 1
        self.last_evolution_time = time.time()

        self.evolution_history.append({
            "generation": self.generation,
            "top_score": ranked[0][1] if ranked else 0,
            "avg_score": sum(s for _, s in ranked) / len(ranked) if ranked else 0,
            "survivors": len(survivors),
            "offspring": len(offspring)
        })

        logger.info(f"Evolution complete: {len(survivors)} survivors, {len(offspring)} offspring")

        return new_population

    def get_stats(self) -> Dict:
        return {
            "generation": self.generation,
            "last_evolution": self.last_evolution_time,
            "history": self.evolution_history[-10:]
        }