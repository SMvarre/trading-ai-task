import numpy as np
from typing import Dict, List
from dataclasses import dataclass


@dataclass
class RewardConfig:
    returns_weight: float = 0.4
    sharpe_weight: float = 0.3
    consistency_bonus: float = 0.1
    drawdown_penalty: float = 0.2


class RewardCalculator:
    def __init__(self, config: RewardConfig = None):
        self.config = config or RewardConfig()

    def calculate_reward(self, metrics: Dict) -> float:
        returns = metrics.get("profit_pct", 0) / 100
        sharpe = metrics.get("sharpe_ratio", 0)
        win_rate = metrics.get("win_rate", 0)
        max_dd = metrics.get("max_drawdown", 0)

        reward = (
            self.config.returns_weight * returns +
            self.config.sharpe_weight * sharpe +
            self.config.consistency_bonus * win_rate -
            self.config.drawdown_penalty * max_dd
        )

        return max(-1.0, min(1.0, reward))

    def calculate_batch_rewards(self, metrics_list: List[Dict]) -> np.ndarray:
        return np.array([self.calculate_reward(m) for m in metrics_list])


class ExperienceReplayBuffer:
    def __init__(self, capacity: int = 10000):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward, next_state):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)

        self.buffer[self.position] = (state, action, reward, next_state)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int):
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        return [self.buffer[i] for i in indices]

    def __len__(self):
        return len(self.buffer)


class RLFeedbackLoop:
    def __init__(self):
        self.reward_calculator = RewardCalculator()
        self.experience_buffer = ExperienceReplayBuffer()
        self.training_history = []

    def record_trade(self, state, action, result_metrics: Dict):
        reward = self.reward_calculator.calculate_reward(result_metrics)
        self.experience_buffer.push(state, action, reward, None)

    def get_training_sample(self, batch_size: int = 32):
        if len(self.experience_buffer) < batch_size:
            return None
        return self.experience_buffer.sample(batch_size)

    def update_agent_policy(self, agent, batch):
        pass

    def get_feedback_summary(self) -> Dict:
        return {
            "buffer_size": len(self.experience_buffer),
            "recent_rewards": [r for _, _, r, _ in self.experience_buffer.buffer[-10:] if r],
            "training_history": self.training_history[-5:]
        }