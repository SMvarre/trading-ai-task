#!/usr/bin/env python3
import sys
import os
import logging
import yaml
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.orchestration.orchestrator import Orchestrator
from src.dashboard.metrics import DashboardServer
from src.memory.strategy_store import StrategyStore, StrategyMemory
from src.rl.reward import RLFeedbackLoop
from src.data.backtest import BacktestEngine, ContinuousBacktest
from src.agents.factory import AgentFactory

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def initialize_backtest(config: dict, data_pipeline):
    backtest_engine = BacktestEngine(
        initial_capital=10000,
        commission=0.001
    )
    continuous_backtest = ContinuousBacktest(backtest_engine, data_pipeline)
    return continuous_backtest


def run_evolution_cycle(orchestrator: Orchestrator, continuous_backtest: ContinuousBacktest, config: dict):
    logger.info("Running evolution cycle evaluation")

    symbols = config.get("trading", {}).get("symbols", ["BTC-USD"])
    timeframe = config.get("trading", {}).get("timeframes", ["1h"])[0]

    for agent in orchestrator.population:
        if agent.is_active:
            result = continuous_backtest.evaluate_agent(agent, symbols[0], timeframe)
            logger.info(f"Agent {agent.id[:8]} - Sharpe: {result['sharpe_ratio']:.2f}, "
                        f"Profit: {result['profit_pct']:.2f}%, Win Rate: {result['win_rate']:.2%}")


def main():
    parser = argparse.ArgumentParser(description="EvoTrade AI - Self-Evolving Trading System")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--no-dashboard", action="store_true", help="Disable dashboard")
    parser.add_argument("--run-once", action="store_true", help="Run single evaluation and exit")
    args = parser.parse_args()

    config = load_config(args.config)
    logger.info("EvoTrade AI starting up")

    orchestrator = Orchestrator(config.get("system", {}))
    orchestrator.initialize_population()
    orchestrator.start()

    continuous_backtest = initialize_backtest(config, orchestrator.data_pipeline)

    strategy_store = StrategyStore()
    strategy_memory = StrategyMemory(strategy_store)

    rl_feedback = RLFeedbackLoop()

    if not args.no_dashboard:
        dashboard = DashboardServer(
            host=config.get("dashboard", {}).get("host", "0.0.0.0"),
            port=config.get("dashboard", {}).get("port", 8000)
        )
        dashboard.set_orchestrator(orchestrator)
        dashboard.start()
        logger.info("Dashboard started on http://localhost:8000")

    logger.info("Running initial population evaluation")
    run_evolution_cycle(orchestrator, continuous_backtest, config)

    logger.info("EvoTrade AI is now running.")

    try:
        if args.run_once:
            logger.info("Running single evaluation cycle and exiting")
            run_evolution_cycle(orchestrator, continuous_backtest, config)

            print("\n=== P&L Summary ===")
            print(f"Symbol: {config.get('trading', {}).get('symbols', ['N/A'])[0]}")
            print(f"Timeframe: {config.get('trading', {}).get('timeframes', ['N/A'])[0]}")
            trading_data = config.get('trading', {}).get('data', {})
            print(f"Period: {trading_data.get('start_date', 'N/A')} to {trading_data.get('end_date', 'N/A')}")
            print(f"\n{'Agent ID':<12} {'Sharpe':>8} {'PnL %':>10} {'Win Rate':>10}")
            print("-" * 42)

            results = []
            for agent in orchestrator.population:
                if agent.is_active:
                    strategy_memory.record_agent_performance(agent)
                    print(f"{agent.id[:8]:<12} {agent.metrics.sharpe_ratio:>8.2f} {agent.metrics.profit_pct:>9.2f}% {agent.metrics.win_rate:>9.2f}%")
                    results.append((agent.metrics.sharpe_ratio, agent.metrics.profit_pct))

            winners = sum(1 for s, p in results if p > 0)
            total_pnl = sum(p for _, p in results)
            avg_sharpe = sum(s for s, _ in results) / len(results) if results else 0

            print("-" * 42)
            print(f"Winners: {winners}/{len(results)} ({winners/len(results)*100:.0f}%)")
            print(f"Total PnL: {total_pnl:+.2f}%")
            print(f"Avg Sharpe: {avg_sharpe:.2f}")

            patterns = strategy_memory.get_learned_patterns()
            logger.info(f"Learned patterns - Top architectures: {patterns['top_architectures']}")
            orchestrator.stop()
            logger.info("EvoTrade AI completed")
            sys.exit(0)
        else:
            while True:
                import time
                time.sleep(60)

                run_evolution_cycle(orchestrator, continuous_backtest, config)

                for agent in orchestrator.population:
                    if agent.is_active:
                        strategy_memory.record_agent_performance(agent)

                patterns = strategy_memory.get_learned_patterns()
                logger.info(f"Learned patterns - Top architectures: {patterns['top_architectures']}")

    except KeyboardInterrupt:
        logger.info("Shutting down...")
        orchestrator.stop()
        logger.info("EvoTrade AI stopped")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()