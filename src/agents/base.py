import uuid
import time
import random
import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from enum import Enum


class ArchitectureType(Enum):
    LSTM = "lstm"
    TRANSFORMER = "transformer"
    CNN = "cnn"
    GRU = "gru"
    HYBRID = "hybrid"


class StrategyType(Enum):
    TREND_FOLLOWING = "trend_following"
    MEAN_REVERSION = "mean_reversion"
    BREAKOUT = "breakout"
    MOMENTUM = "momentum"
    GRID = "grid"
    PAIRS = "pairs"
    ARBITRAGE = "arbitrage"


INDICATORS = [
    "rsi", "macd", "bollinger", "atr", "stochastic",
    "ichimoku", "adx", "williams", "cci", "obv",
    "sma_5", "sma_20", "sma_50", "ema_12", "ema_26",
    "volume", "vwap", "momentum"
]

STRATEGIES = [s.value for s in StrategyType]


@dataclass
class AgentMetrics:
    sharpe_ratio: float = 0.0
    profit_pct: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    total_trades: int = 0
    avg_trade_duration: float = 0.0
    last_updated: float = field(default_factory=time.time)


@dataclass
class AgentConfig:
    architecture: ArchitectureType
    indicators: List[str]
    strategy: StrategyType
    risk_params: Dict[str, float]
    input_features: int = 20
    hidden_size: int = 128
    num_layers: int = 2


class TradingAgent(nn.Module):
    def __init__(self, config: AgentConfig):
        super().__init__()
        self.id = str(uuid.uuid4())
        self.config = config
        self.generation = 0
        self.metrics = AgentMetrics()
        self.created_at = time.time()
        self.is_active = True
        self._init_model()

    def _init_model(self):
        self.input_projection = nn.Linear(self.config.input_features, self.config.hidden_size)

        if self.config.architecture == ArchitectureType.LSTM:
            self.rnn = nn.LSTM(
                self.config.hidden_size,
                self.config.hidden_size,
                self.config.num_layers,
                batch_first=True
            )
        elif self.config.architecture in [ArchitectureType.GRU, ArchitectureType.HYBRID]:
            self.rnn = nn.GRU(
                self.config.hidden_size,
                self.config.hidden_size,
                self.config.num_layers,
                batch_first=True
            )
        elif self.config.architecture == ArchitectureType.CNN:
            self.conv1 = nn.Conv1d(self.config.hidden_size, 64, kernel_size=3, padding=1)
            self.conv2 = nn.Conv1d(64, 32, kernel_size=3, padding=1)
            self.cnn_projection = nn.Linear(32, self.config.hidden_size)
        elif self.config.architecture == ArchitectureType.TRANSFORMER:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.config.hidden_size,
                nhead=8,
                dim_feedforward=self.config.hidden_size * 4,
                batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.action_head = nn.Sequential(
            nn.Linear(self.config.hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 3)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x)

        if x.dim() == 2:
            x = x.unsqueeze(1)

        if self.config.architecture in [ArchitectureType.LSTM, ArchitectureType.GRU, ArchitectureType.HYBRID]:
            out, _ = self.rnn(x)
            x = out[:, -1, :]
        elif self.config.architecture == ArchitectureType.CNN:
            x = x.transpose(1, 2)
            x = torch.relu(self.conv1(x))
            x = torch.relu(self.conv2(x))
            x = x.mean(dim=2)
            x = self.cnn_projection(x)
        elif self.config.architecture == ArchitectureType.TRANSFORMER:
            x = self.transformer(x)
            x = x[:, -1, :]

        return self.action_head(x)

    def predict(self, features: np.ndarray) -> int:
        with torch.no_grad():
            tensor = torch.FloatTensor(features).unsqueeze(0)
            logits = self.forward(tensor)
            return torch.argmax(logits, dim=1).item()

    def predict_batch(self, features: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            tensor = torch.FloatTensor(features)
            logits = self.forward(tensor)
            return torch.argmax(logits, dim=1).numpy()

    def get_weights(self) -> bytes:
        import pickle
        return pickle.dumps(self.state_dict())

    def set_weights(self, weights: bytes):
        import pickle
        state_dict = pickle.loads(weights)
        self.load_state_dict(state_dict)

    def mutate(self, mutation_type: str, rate: float):
        if random.random() > rate:
            return

        if mutation_type == "parameter":
            self._mutate_parameters()
        elif mutation_type == "architecture":
            self._mutate_architecture()
        elif mutation_type == "indicators":
            self._mutate_indicators()
        elif mutation_type == "risk":
            self._mutate_risk()

    def _mutate_parameters(self):
        with torch.no_grad():
            for param in self.parameters():
                if random.random() < 0.3:
                    noise = torch.randn_like(param) * 0.1
                    param.add_(noise)

    def _mutate_architecture(self):
        if random.random() < 0.5 and self.config.num_layers < 4:
            self.config.num_layers += 1
        elif self.config.num_layers > 1:
            self.config.num_layers -= 1

        self.config.hidden_size = random.choice([64, 128, 256, 512])
        self._init_model()

    def _mutate_indicators(self):
        if random.random() < 0.5 and len(self.config.indicators) < 6:
            available = set(INDICATORS) - set(self.config.indicators)
            if available:
                self.config.indicators.append(random.choice(list(available)))
        elif len(self.config.indicators) > 3:
            idx = random.randint(0, len(self.config.indicators) - 1)
            self.config.indicators.pop(idx)

    def _mutate_risk(self):
        risk_keys = list(self.config.risk_params.keys())
        key = random.choice(risk_keys)
        delta = random.uniform(-0.1, 0.1)
        self.config.risk_params[key] = max(0.01, self.config.risk_params[key] + delta)

    def clone(self) -> "TradingAgent":
        new_config = AgentConfig(
            architecture=self.config.architecture,
            indicators=self.config.indicators.copy(),
            strategy=self.config.strategy,
            risk_params=self.config.risk_params.copy(),
            input_features=self.config.input_features,
            hidden_size=self.config.hidden_size,
            num_layers=self.config.num_layers
        )
        new_agent = TradingAgent(new_config)
        new_agent.load_state_dict(self.state_dict())
        new_agent.generation = self.generation + 1
        return new_agent

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "architecture": self.config.architecture.value,
            "indicators": self.config.indicators,
            "strategy": self.config.strategy.value,
            "risk_params": self.config.risk_params,
            "generation": self.generation,
            "metrics": {
                "sharpe_ratio": self.metrics.sharpe_ratio,
                "profit_pct": self.metrics.profit_pct,
                "max_drawdown": self.metrics.max_drawdown,
                "win_rate": self.metrics.win_rate,
                "total_trades": self.metrics.total_trades
            },
            "is_active": self.is_active,
            "created_at": self.created_at
        }