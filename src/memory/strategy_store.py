import json
import time
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
import sqlite3

logger = logging.getLogger(__name__)


@dataclass
class StrategySnapshot:
    agent_id: str
    generation: int
    architecture: str
    indicators: List[str]
    strategy: str
    sharpe_ratio: float
    profit_pct: float
    max_drawdown: float
    win_rate: float
    timestamp: float


class StrategyStore:
    def __init__(self, db_path: str = "strategy_memory.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS strategies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_id TEXT NOT NULL,
                generation INTEGER,
                architecture TEXT,
                indicators TEXT,
                strategy TEXT,
                sharpe_ratio REAL,
                profit_pct REAL,
                max_drawdown REAL,
                win_rate REAL,
                timestamp REAL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS population_archive (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                generation INTEGER,
                agent_id TEXT NOT NULL,
                performance REAL,
                timestamp REAL
            )
        """)

        conn.commit()
        conn.close()

    def save_strategy(self, snapshot: StrategySnapshot):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO strategies (
                agent_id, generation, architecture, indicators, strategy,
                sharpe_ratio, profit_pct, max_drawdown, win_rate, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            snapshot.agent_id,
            snapshot.generation,
            snapshot.architecture,
            json.dumps(snapshot.indicators),
            snapshot.strategy,
            snapshot.sharpe_ratio,
            snapshot.profit_pct,
            snapshot.max_drawdown,
            snapshot.win_rate,
            snapshot.timestamp
        ))

        conn.commit()
        conn.close()

    def get_best_strategies(self, limit: int = 10) -> List[Dict]:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT * FROM strategies
            ORDER BY sharpe_ratio DESC
            LIMIT ?
        """, (limit,))

        rows = cursor.fetchall()
        conn.close()

        return [self._row_to_dict(row) for row in rows]

    def get_strategies_by_generation(self, generation: int) -> List[Dict]:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT * FROM strategies
            WHERE generation = ?
            ORDER BY sharpe_ratio DESC
        """, (generation,))

        rows = cursor.fetchall()
        conn.close()

        return [self._row_to_dict(row) for row in rows]

    def _row_to_dict(self, row) -> Dict:
        return {
            "id": row[0],
            "agent_id": row[1],
            "generation": row[2],
            "architecture": row[3],
            "indicators": json.loads(row[4]),
            "strategy": row[5],
            "sharpe_ratio": row[6],
            "profit_pct": row[7],
            "max_drawdown": row[8],
            "win_rate": row[9],
            "timestamp": row[10]
        }

    def archive_population(self, generation: int, agents: List[Any]):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        for agent in agents:
            cursor.execute("""
                INSERT INTO population_archive (generation, agent_id, performance, timestamp)
                VALUES (?, ?, ?, ?)
            """, (generation, agent.id, agent.metrics.sharpe_ratio, time.time()))

        conn.commit()
        conn.close()


class StrategyMemory:
    def __init__(self, store: StrategyStore):
        self.store = store
        self.hot_cache = {}
        self.ttl = 3600

    def record_agent_performance(self, agent):
        snapshot = StrategySnapshot(
            agent_id=agent.id,
            generation=agent.generation,
            architecture=agent.config.architecture.value,
            indicators=agent.config.indicators,
            strategy=agent.config.strategy.value,
            sharpe_ratio=agent.metrics.sharpe_ratio,
            profit_pct=agent.metrics.profit_pct,
            max_drawdown=agent.metrics.max_drawdown,
            win_rate=agent.metrics.win_rate,
            timestamp=time.time()
        )

        self.store.save_strategy(snapshot)
        self.hot_cache[agent.id] = snapshot

    def get_learned_patterns(self) -> Dict:
        best_strategies = self.store.get_best_strategies(limit=20)

        patterns = {
            "top_architectures": {},
            "top_indicators": {},
            "top_strategies": {}
        }

        for s in best_strategies:
            arch = s["architecture"]
            patterns["top_architectures"][arch] = patterns["top_architectures"].get(arch, 0) + 1

            for ind in s["indicators"]:
                patterns["top_indicators"][ind] = patterns["top_indicators"].get(ind, 0) + 1

            strat = s["strategy"]
            patterns["top_strategies"][strat] = patterns["top_strategies"].get(strat, 0) + 1

        return patterns