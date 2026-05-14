import numpy as np
import pandas as pd
from typing import Dict, List


class IndicatorEngine:
    @staticmethod
    def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        df["rsi"] = IndicatorEngine.rsi(df["close"])
        df["macd"], df["macd_signal"], df["macd_hist"] = IndicatorEngine.macd(df["close"])
        df["bollinger_upper"], df["bollinger_middle"], df["bollinger_lower"] = IndicatorEngine.bollinger_bands(df["close"])
        df["atr"] = IndicatorEngine.atr(df["high"], df["low"], df["close"])
        df["stochastic"] = IndicatorEngine.stochastic(df["high"], df["low"], df["close"])
        df["adx"] = IndicatorEngine.adx(df["high"], df["low"], df["close"])
        df["williams"] = IndicatorEngine.williams(df["high"], df["low"], df["close"])
        df["cci"] = IndicatorEngine.cci(df["high"], df["low"], df["close"])
        df["obv"] = IndicatorEngine.obv(df["close"], df["volume"])

        for window in [5, 20, 50]:
            df[f"sma_{window}"] = df["close"].rolling(window).mean()
            df[f"ema_{window}"] = df["close"].ewm(span=window, adjust=False).mean()

        df["vwap"] = IndicatorEngine.vwap(df["high"], df["low"], df["close"], df["volume"])
        df["momentum"] = IndicatorEngine.momentum(df["close"])
        df["volume"] = df["volume"]

        return df.fillna(0)

    @staticmethod
    def rsi(prices: pd.Series, period: int = 14) -> pd.Series:
        delta = prices.diff()
        gain = delta.where(delta > 0, 0).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss.replace(0, 1e-10)
        return 100 - (100 / (1 + rs))

    @staticmethod
    def macd(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
        ema_fast = prices.ewm(span=fast, adjust=False).mean()
        ema_slow = prices.ewm(span=slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        macd_signal = macd.ewm(span=signal, adjust=False).mean()
        macd_hist = macd - macd_signal
        return macd, macd_signal, macd_hist

    @staticmethod
    def bollinger_bands(prices: pd.Series, period: int = 20, num_std: float = 2.0):
        middle = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()
        upper = middle + (std * num_std)
        lower = middle - (std * num_std)
        return upper, middle, lower

    @staticmethod
    def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14):
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window=period).mean()

    @staticmethod
    def stochastic(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14):
        lowest_low = low.rolling(window=period).min()
        highest_high = high.rolling(window=period).max()
        return 100 * ((close - lowest_low) / (highest_high - lowest_low).replace(0, 1e-10))

    @staticmethod
    def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14):
        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

        tr = IndicatorEngine.atr(high, low, close, period)
        plus_di = 100 * (plus_dm.rolling(window=period).mean() / tr.replace(0, 1e-10))
        minus_di = 100 * (minus_dm.rolling(window=period).mean() / tr.replace(0, 1e-10))

        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, 1e-10)
        return dx.rolling(window=period).mean()

    @staticmethod
    def williams(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14):
        highest_high = high.rolling(window=period).max()
        lowest_low = low.rolling(window=period).min()
        return -100 * ((highest_high - close) / (highest_high - lowest_low).replace(0, 1e-10))

    @staticmethod
    def cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20):
        tp = (high + low + close) / 3
        sma = tp.rolling(window=period).mean()
        mad = tp.rolling(window=period).apply(lambda x: np.abs(x - x.mean()).mean())
        return (tp - sma) / (0.015 * mad.replace(0, 1e-10))

    @staticmethod
    def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
        obv = pd.Series(index=close.index, dtype=float)
        obv.iloc[0] = volume.iloc[0]
        for i in range(1, len(close)):
            if close.iloc[i] > close.iloc[i-1]:
                obv.iloc[i] = obv.iloc[i-1] + volume.iloc[i]
            elif close.iloc[i] < close.iloc[i-1]:
                obv.iloc[i] = obv.iloc[i-1] - volume.iloc[i]
            else:
                obv.iloc[i] = obv.iloc[i-1]
        return obv

    @staticmethod
    def vwap(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
        typical_price = (high + low + close) / 3
        return (typical_price * volume).cumsum() / volume.cumsum()

    @staticmethod
    def momentum(prices: pd.Series, period: int = 10) -> pd.Series:
        return prices.diff(period)