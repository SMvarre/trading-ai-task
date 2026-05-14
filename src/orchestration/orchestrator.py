import time
import logging
import threading
import multiprocessing as mp
from typing import List, Dict, Optional, Any
from dataclasses import dataclass

from ..agents.base import TradingAgent
from ..agents.factory import AgentFactory
from ..evolution.engine import EvolutionEngine, EvolutionConfig
from ..data.market_data import MarketDataProvider, DataPipeline
from .worker import WorkerPool, GPUManager

logger = logging.getLogger(__name__)


@dataclass
class SystemStats:
    population_size: int
    active_agents: int
    generation: int
    last_evolution: float
    top_performance: float
    avg_performance: float


class SelfHealingExecutor:
    def __init__(self):
        self.failure_count = 0
        self.max_retries = 3

    def execute_with_retry(self, func, *args, **kwargs):
        for attempt in range(self.max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                self.failure_count += 1
                logger.warning(f"Execution attempt {attempt + 1} failed: {e}")
                if attempt == self.max_retries - 1:
                    logger.error(f"Max retries exceeded: {e}")
                    return None


class Orchestrator:
    def __init__(self, config: Dict):
        self.config = config
        self.population: List[TradingAgent] = []
        self.evolution_config = EvolutionConfig(
            population_size=config.get("population_size", 100),
            kill_threshold=config.get("kill_threshold", 50),
            reproduce_count=config.get("reproduce_count", 10)
        )
        self.evolution_engine = EvolutionEngine(self.evolution_config)

        symbols = config.get("symbols", ["BTC-USD", "ETH-USD"])
        timeframes = config.get("timeframes", ["1h", "4h"])
        data_config = config.get("data", {})
        start_date = data_config.get("start_date")
        end_date = data_config.get("end_date")

        self.data_provider = MarketDataProvider(symbols, timeframes, start_date, end_date)
        self.data_pipeline = DataPipeline(self.data_provider)

        num_workers = config.get("workers", 3)
        self.worker_pool = WorkerPool(num_workers)
        self.gpu_manager = GPUManager()
        self.executor = SelfHealingExecutor()

        self._running = False
        self._monitor_thread = None

    def initialize_population(self):
        logger.info("Initializing population")
        self.population = AgentFactory.create_population(
            self.evolution_config.population_size
        )
        logger.info(f"Created {len(self.population)} agents")

    def start(self):
        self._running = True

        agent_assignments = self._distribute_agents()
        self.worker_pool.start(agent_assignments)

        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()

        logger.info("Orchestrator started")

    def _distribute_agents(self) -> Dict[int, List[str]]:
        assignments = {}
        agents_per_worker = len(self.population) // self.worker_pool.num_workers

        for i in range(self.worker_pool.num_workers):
            start_idx = i * agents_per_worker
            end_idx = start_idx + agents_per_worker if i < self.worker_pool.num_workers - 1 else len(self.population)
            assignments[i] = [agent.id for agent in self.population[start_idx:end_idx]]

        return assignments

    def _monitor_loop(self):
        while self._running:
            try:
                self._check_evolution()
                self._process_results()
            except Exception as e:
                logger.error(f"Monitor loop error: {e}")

            time.sleep(60)

    def _check_evolution(self):
        interval_hours = self.config.get("evolution_interval_hours", 24)

        if self.evolution_engine.should_evolve(interval_hours):
            self.trigger_evolution()

    def trigger_evolution(self):
        logger.info("Triggering evolution")
        self.population = self.evolution_engine.evolve(self.population)

        for agent in self.population:
            agent.is_active = True

    def _process_results(self):
        while True:
            result = self.worker_pool.get_result(timeout=0.1)
            if result is None:
                break

            if "error" in result:
                logger.error(f"Worker error: {result}")

    def get_system_stats(self) -> SystemStats:
        active = sum(1 for a in self.population if a.is_active)
        top_score = max((a.metrics.sharpe_ratio for a in self.population if a.is_active), default=0)
        avg_score = sum(a.metrics.sharpe_ratio for a in self.population if a.is_active) / max(active, 1)

        return SystemStats(
            population_size=len(self.population),
            active_agents=active,
            generation=self.evolution_engine.generation,
            last_evolution=self.evolution_engine.last_evolution_time,
            top_performance=top_score,
            avg_performance=avg_score
        )

    def get_agent_info(self, agent_id: str) -> Optional[Dict]:
        for agent in self.population:
            if agent.id == agent_id:
                return agent.to_dict()
        return None

    def get_top_agents(self, n: int = 10) -> List[Dict]:
        sorted_agents = sorted(
            [(a, a.metrics.sharpe_ratio) for a in self.population if a.is_active],
            key=lambda x: x[1],
            reverse=True
        )
        return [agent.to_dict() for agent, _ in sorted_agents[:n]]

    def stop(self):
        self._running = False
        self.worker_pool.shutdown()
        logger.info("Orchestrator stopped")