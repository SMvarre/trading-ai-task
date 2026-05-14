import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import random
import time
import yfinance as yf


class MarketDataProvider:
    def __init__(self, symbols: List[str], timeframes: List[str], start_date: str = None, end_date: str = None):
        self.symbols = symbols
        self.timeframes = timeframes
        self.start_date = start_date
        self.end_date = end_date
        self._cache = {}
        self._yf_timeframe_map = {
            "1m": "1m",
            "5m": "5m",
            "15m": "15m",
            "30m": "30m",
            "1h": "1h",
            "4h": "4h",
            "1d": "1d",
            "1wk": "1wk",
            "1mo": "1mo",
        }

    def get_historical_data(self, symbol: str, timeframe: str, lookback_candles: int = 5000) -> pd.DataFrame:
        cache_key = f"{symbol}_{timeframe}_{lookback_candles}"

        if cache_key in self._cache:
            return self._cache[cache_key]

        df = self._fetch_from_yfinance(symbol, timeframe, lookback_candles)
        self._cache[cache_key] = df
        return df

    def _fetch_from_yfinance(self, symbol: str, timeframe: str, lookback_candles: int) -> pd.DataFrame:
        yf_timeframe = self._yf_timeframe_map.get(timeframe, "1d")

        try:
            ticker = yf.Ticker(symbol)
            if self.start_date and self.end_date:
                df = ticker.history(start=self.start_date, end=self.end_date, interval=yf_timeframe)
            else:
                period_map = {
                    "1m": "5d",
                    "5m": "60d",
                    "15m": "60d",
                    "30m": "60d",
                    "1h": "2y",
                    "4h": "2y",
                    "1d": "5y",
                    "1wk": "5y",
                    "1mo": "5y",
                }
                period = period_map.get(yf_timeframe, "730d")
                df = ticker.history(period=period, interval=yf_timeframe)

            if df.empty:
                return self._generate_synthetic_data(lookback_candles)
            df = df.reset_index()
            df.columns = [col.lower() for col in df.columns]
            if "date" in df.columns:
                df = df.rename(columns={"date": "timestamp"})
            elif "datetime" in df.columns:
                df = df.rename(columns={"datetime": "timestamp"})
            required_cols = ["timestamp", "open", "high", "low", "close", "volume"]
            if not all(col in df.columns for col in required_cols):
                return self._generate_synthetic_data(lookback_candles)
            return df
        except Exception:
            return self._generate_synthetic_data(lookback_candles)

    def _generate_synthetic_data(self, n: int) -> pd.DataFrame:
        dates = pd.date_range(end=pd.Timestamp.now(), periods=n, freq="1h")

        price = 100.0
        prices = [price]
        for _ in range(n - 1):
            change = random.gauss(0, 0.02)
            price = price * (1 + change)
            prices.append(price)

        base_prices = np.array(prices)

        data = {
            "timestamp": dates,
            "open": base_prices * (1 + np.random.uniform(-0.005, 0.005, n)),
            "high": base_prices * (1 + np.random.uniform(0, 0.02, n)),
            "low": base_prices * (1 + np.random.uniform(-0.02, 0, n)),
            "close": base_prices,
            "volume": np.random.uniform(1000, 10000, n)
        }

        df = pd.DataFrame(data)
        return df

    def get_live_data(self, symbol: str) -> Dict:
        return {
            "symbol": symbol,
            "price": random.uniform(90, 110),
            "timestamp": time.time(),
            "volume": random.randint(1000, 10000)
        }

    def subscribe_live(self, symbols: List[str], callback):
        pass


class DataPipeline:
    def __init__(self, provider: MarketDataProvider):
        self.provider = provider

    def prepare_features(self, df: pd.DataFrame, indicators: List[str]) -> np.ndarray:
        from ..agents.indicators import IndicatorEngine
        df_with_indicators = IndicatorEngine.compute_all_indicators(df)

        available_columns = [col for col in indicators if col in df_with_indicators.columns]

        if not available_columns:
            available_columns = ["close", "volume", "rsi", "macd", "atr"]

        feature_cols = df_with_indicators[available_columns].tail(100)

        min_cols = min(len(available_columns), 20)
        if feature_cols.shape[1] < min_cols:
            for i in range(feature_cols.shape[1], min_cols):
                feature_cols[f"feature_{i}"] = 0

        features = feature_cols.values[:100, :min_cols]
        return features

    def prepare_batch(self, symbol: str, timeframe: str, indicators: List[str], batch_size: int) -> np.ndarray:
        df = self.provider.get_historical_data(symbol, timeframe)
        full_features = self.prepare_features(df, indicators)

        if len(full_features) < batch_size:
            padded = np.zeros((batch_size, full_features.shape[1]))
            padded[:len(full_features)] = full_features
            return padded

        indices = np.linspace(0, len(full_features) - 1, batch_size, dtype=int)
        return full_features[indices]