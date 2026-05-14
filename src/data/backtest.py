import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from ..agents.base import TradingAgent


class BacktestEngine:
    def __init__(self, initial_capital: float = 10000, commission: float = 0.001):
        self.initial_capital = initial_capital
        self.commission = commission

    def run_backtest(self, agent: TradingAgent, df: pd.DataFrame, indicators: List[str]) -> Dict:
        from .market_data import DataPipeline
        from ..agents.indicators import IndicatorEngine

        df = IndicatorEngine.compute_all_indicators(df)

        available_indicators = [ind for ind in indicators if ind in df.columns]
        if not available_indicators:
            available_indicators = ["close", "volume", "rsi", "macd"]

        feature_cols = df[available_indicators].values
        feature_cols = np.nan_to_num(feature_cols, nan=0.0)

        expected_features = agent.config.input_features
        if feature_cols.shape[1] < expected_features:
            padding = np.zeros((feature_cols.shape[0], expected_features - feature_cols.shape[1]))
            feature_cols = np.hstack([feature_cols, padding])

        capital = self.initial_capital
        position = 0
        entry_price = 0
        trades = []
        equity_curve = [capital]

        risk_params = agent.config.risk_params
        stop_loss = risk_params.get("stop_loss", 0.05)
        take_profit = risk_params.get("take_profit", 0.10)
        position_size = risk_params.get("position_size", 0.1)

        step = max(1, (len(feature_cols) - 10) // 100)
        for i in range(10, len(feature_cols) - 1, step):
            features = feature_cols[i:i+1]
            action = agent.predict(features)

            if action == 1 and position == 0:
                shares = (capital * position_size) / feature_cols[i, 0]
                cost = shares * feature_cols[i, 0] * (1 + self.commission)
                if cost <= capital:
                    capital -= cost
                    position = shares
                    entry_price = feature_cols[i, 0]
                    trades.append({"type": "buy", "price": entry_price, "index": i})

            elif action == 2 and position > 0:
                proceeds = position * feature_cols[i, 0] * (1 - self.commission)
                capital += proceeds
                trades.append({"type": "sell", "price": feature_cols[i, 0], "index": i, "profit": (feature_cols[i, 0] - entry_price) / entry_price})
                position = 0
                entry_price = 0

            elif position > 0:
                current_price = feature_cols[i, 0]
                pnl_pct = (current_price - entry_price) / entry_price

                if pnl_pct <= -stop_loss or pnl_pct >= take_profit:
                    proceeds = position * current_price * (1 - self.commission)
                    capital += proceeds
                    trades.append({"type": "sell", "price": current_price, "index": i, "reason": "stop"})
                    position = 0
                    entry_price = 0

            portfolio_value = capital + (position * feature_cols[i, 0] if position > 0 else 0)
            equity_curve.append(portfolio_value)

        if position > 0:
            final_price = feature_cols[-1, 0]
            capital += position * final_price * (1 - self.commission)

        return self._calculate_metrics(equity_curve, trades)

    def _calculate_metrics(self, equity_curve: List[float], trades: List[Dict]) -> Dict:
        equity = np.array(equity_curve)
        returns = np.diff(equity) / equity[:-1]

        total_return = (equity[-1] - self.initial_capital) / self.initial_capital
        sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(252) if len(returns) > 0 else 0

        peak = equity[0]
        max_dd = 0
        for val in equity:
            if val > peak:
                peak = val
            dd = (peak - val) / peak
            if dd > max_dd:
                max_dd = dd

        winning_trades = [t for t in trades if t.get("profit", 0) > 0]
        win_rate = len(winning_trades) / len(trades) if trades else 0

        return {
            "sharpe_ratio": sharpe,
            "profit_pct": total_return * 100,
            "max_drawdown": max_dd,
            "win_rate": win_rate,
            "total_trades": len(trades),
            "equity_curve": equity_curve
        }


class ContinuousBacktest:
    def __init__(self, backtest_engine: BacktestEngine, data_pipeline):
        self.backtest = backtest_engine
        self.pipeline = data_pipeline
        self.results_cache = {}

    def evaluate_agent(self, agent: TradingAgent, symbol: str, timeframe: str) -> Dict:
        cache_key = f"{agent.id}_{symbol}_{timeframe}"

        if cache_key in self.results_cache:
            return self.results_cache[cache_key]

        df = self.pipeline.provider.get_historical_data(symbol, timeframe)
        results = self.backtest.run_backtest(agent, df, agent.config.indicators)

        agent.metrics.sharpe_ratio = results["sharpe_ratio"]
        agent.metrics.profit_pct = results["profit_pct"]
        agent.metrics.max_drawdown = results["max_drawdown"]
        agent.metrics.win_rate = results["win_rate"]
        agent.metrics.total_trades = results["total_trades"]

        self.results_cache[cache_key] = results
        return results

    def evaluate_population(self, agents: List[TradingAgent], symbol: str, timeframe: str) -> List[Dict]:
        results = []
        for agent in agents:
            if agent.is_active:
                result = self.evaluate_agent(agent, symbol, timeframe)
                results.append(result)
        return results