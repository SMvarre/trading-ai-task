# EvoTrade AI - Self-Evolving Trading Ecosystem

## Project Overview
- **Project Name**: EvoTrade AI
- **Type**: Self-evolving multi-agent trading system
- **Core Functionality**: 100 neural network trading agents that evolve through genetic selection every 24 hours
- **Target Users**: Quantitative traders, algo-trading systems

## Architecture

### System Components
```
┌─────────────────────────────────────────────────────────────────┐
│                     ORCHESTRATION LAYER                         │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌───────────┐  │
│  │ Evolution   │ │ Agent       │ │ Data        │ │ Dashboard │  │
│  │ Engine      │ │ Manager     │ │ Pipeline    │ │ Server    │  │
│  └─────────────┘ └─────────────┘ └─────────────┘ └───────────┘  │
├─────────────────────────────────────────────────────────────────┤
│                     DISTRIBUTED EXECUTION                       │
│  ┌───────────┐ ┌───────────┐ ┌───────────┐ ┌───────────────┐    │
│  │ Worker 1  │ │ Worker 2  │ │ Worker N  │ │ GPU Cluster   │    │
│  │ (30 agts) │ │ (30 agts) │ │ (40 agts) │ │ (Inference)   │    │
│  └───────────┘ └───────────┘ └───────────┘ └───────────────┘    │
├─────────────────────────────────────────────────────────────────┤
│                     DATA LAYER                                  │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐                │
│  │ Historical  │ │ Live Market │ │ Strategy    │                │
│  │ Backtest    │ │ Feed        │ │ Memory     │                │
│  └─────────────┘ └─────────────┘ └─────────────┘                │
└─────────────────────────────────────────────────────────────────┘
```

## Agent Specification

### Agent Architecture Types
1. **LSTM-Agent**: Long Short-Term Memory for sequential patterns
2. **Transformer-Agent**: Attention-based for multi-timeframe
3. **CNN-Agent**: Convolutional for pattern recognition
4. **GRU-Agent**: Gated Recurrent for efficient sequence learning
5. **Hybrid-Agent**: Ensemble of above architectures

### Indicator Combinations (Randomly Assigned)
- RSI, MACD, Bollinger Bands, ATR, Stochastic
- Ichimoku Cloud, ADX, Williams %R, CCI, OBV
- Moving Averages (SMA, EMA, WMA), Volume Profile
- Custom combinations: 3-6 indicators per agent

### Strategy Types
- Trend Following
- Mean Reversion
- Breakout Trading
- Momentum
- Grid Trading
- Pairs Trading
- Arbitrage

### Risk Management (Per Agent)
- Position sizing algorithms
- Stop-loss strategies
- Take-profit levels
- Portfolio correlation limits

### Agent State Schema
```python
Agent {
    id: str
    architecture: str
    indicators: List[str]
    strategy: str
    risk_params: dict
    generation: int
    fitness: dict
    model_weights: bytes
    performance_history: List[Metric]
}
```

## Evolution Engine

### Selection Criteria (24h Cycle)
1. **Sharpe Ratio** (40% weight): Risk-adjusted returns
2. **Profit %** (25% weight): Absolute returns
3. **Max Drawdown** (20% weight): Risk metric
4. **Win Rate** (15% weight): Consistency

### Selection Process
- Rank all 100 agents by composite score
- Kill bottom 50 (bottom 50%)
- Keep top 10 as parents
- Top 10 produce 40 offspring (4 each)

### Mutation Types
1. **Parameter Mutation**: Adjust neural network weights
2. **Architecture Mutation**: Add/remove layers, change neurons
3. **Indicator Mutation**: Replace/add/remove indicators
4. **Strategy Mutation**: Switch strategy type
5. **Risk Mutation**: Adjust risk parameters

### Mutation Rates
- Parameter: 30%
- Architecture: 10%
- Indicators: 20%
- Strategy: 10%
- Risk: 15%

## Data Pipeline

### Historical Data
- Multiple timeframes: 1m, 5m, 15m, 1h, 4h, 1d
- Asset classes: Crypto, Stocks, Forex
- Storage: SQLite + Parquet for efficiency

### Live Data
- WebSocket feeds for real-time prices
- Fallback to REST API polling
- 100ms latency target

### Feature Engineering
- Normalized indicators
- Technical patterns
- Volume analysis
- Sentiment features (optional)

## Multi-Agent Orchestration

### Worker Distribution
- 3 worker processes
- ~33 agents per worker
- IPC for result aggregation

### GPU Acceleration
- Batch inference for all agents
- Model quantization support
- CUDA/cuDNN optimization

### Self-Healing
- Process monitoring with restart
- Timeout handling (30s per cycle)
- Graceful degradation

## Strategy Memory

### Types of Memory
1. **Agent Memory**: Individual agent performance
2. **Population Memory**: Best strategies across generations
3. **Market Memory**: Market regime patterns
4. **Archive**: Top performers preserved

### Implementation
- Redis for hot storage
- SQLite for persistence
- Vector database for strategy embeddings

## RL Feedback Loop

### Reward Signals
- Returns
- Risk-adjusted returns
- Consistency bonus
- Drawdown penalty

### Training
- Policy gradient
- Experience replay
- Multi-objective optimization

## Dashboard

### Metrics Displayed
- Generation number
- Top agent performance
- Population diversity
- Portfolio allocation
- Risk metrics
- Real-time PnL

### Technology
- FastAPI + WebSocket
- Vue.js frontend
- Chart.js visualizations

## Acceptance Criteria

1. ✓ 100 agents running in parallel
2. ✓ Evolution happens every 24 hours
3. ✓ Bottom 50 agents eliminated
4. ✓ Top 10 reproduce with mutations
5. ✓ GPU acceleration for inference
6. ✓ Live dashboard with metrics
7. ✓ Self-healing execution
8. ✓ Strategy memory persistence
9. ✓ Distributed across workers
10. ✓ Continuous backtesting

## File Structure
```
/home/laura/trading-ai-task/
├── src/
│   ├── agents/
│   │   ├── base.py
│   │   ├── factory.py
│   │   ├── architectures/
│   │   │   ├── lstm.py
│   │   │   ├── transformer.py
│   │   │   ├── cnn.py
│   │   │   └── gru.py
│   │   └── indicators.py
│   ├── evolution/
│   │   ├── engine.py
│   │   ├── selector.py
│   │   ├── mutator.py
│   │   └── crossover.py
│   ├── data/
│   │   ├── market_data.py
│   │   ├── backtest.py
│   │   └── feature_engineering.py
│   ├── orchestration/
│   │   ├── worker.py
│   │   ├── orchestrator.py
│   │   └── gpu_manager.py
│   ├── memory/
│   │   ├── strategy_store.py
│   │   └── redis_cache.py
│   ├── rl/
│   │   ├── reward.py
│   │   └── training.py
│   └── dashboard/
│       ├── api.py
│       └── metrics.py
├── tests/
├── run.py
├── requirements.txt
└── config.yaml
```