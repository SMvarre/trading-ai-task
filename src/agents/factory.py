import random
from typing import List
from .base import (
    TradingAgent, AgentConfig, ArchitectureType, StrategyType, INDICATORS, STRATEGIES
)


class AgentFactory:
    @staticmethod
    def create_random_agent(generation: int = 0) -> TradingAgent:
        config = AgentConfig(
            architecture=random.choice(list(ArchitectureType)),
            indicators=AgentFactory._random_indicators(),
            strategy=random.choice(list(StrategyType)),
            risk_params=AgentFactory._random_risk_params(),
            input_features=random.choice([10, 15, 20, 25]),
            hidden_size=random.choice([64, 128, 256]),
            num_layers=random.randint(1, 3)
        )

        agent = TradingAgent(config)
        agent.generation = generation
        return agent

    @staticmethod
    def _random_indicators() -> List[str]:
        num_indicators = random.randint(3, 6)
        return random.sample(INDICATORS, num_indicators)

    @staticmethod
    def _random_risk_params() -> dict:
        return {
            "position_size": random.uniform(0.02, 0.1),
            "stop_loss": random.uniform(0.02, 0.08),
            "take_profit": random.uniform(0.05, 0.15),
            "max_drawdown_limit": random.uniform(0.1, 0.25),
            "leverage": random.uniform(1.0, 3.0)
        }

    @staticmethod
    def create_population(size: int, generation: int = 0) -> List[TradingAgent]:
        return [AgentFactory.create_random_agent(generation) for _ in range(size)]

    @staticmethod
    def create_from_parent(parent: TradingAgent) -> TradingAgent:
        child = parent.clone()
        mutation_types = ["parameter", "architecture", "indicators", "risk"]
        for mt in mutation_types:
            rates = {"parameter": 0.3, "architecture": 0.1, "indicators": 0.2, "risk": 0.15}
            child.mutate(mt, rates.get(mt, 0.1))

        if random.random() < 0.1:
            old_strategy = child.config.strategy
            new_strategy = random.choice([s for s in StrategyType if s != old_strategy])
            child.config.strategy = new_strategy

        return child