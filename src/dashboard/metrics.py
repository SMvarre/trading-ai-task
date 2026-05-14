import time
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import asyncio
import json

logger = logging.getLogger(__name__)


@dataclass
class DashboardMetrics:
    generation: int
    population_size: int
    active_agents: int
    top_performer: Dict
    avg_sharpe: float
    avg_profit: float
    avg_drawdown: float
    architecture_distribution: Dict
    timestamp: float


class MetricsAggregator:
    def __init__(self):
        self.history = []

    def aggregate(self, agents: List[Any]) -> DashboardMetrics:
        active = [a for a in agents if a.is_active]

        if not active:
            return DashboardMetrics(
                generation=0,
                population_size=0,
                active_agents=0,
                top_performer={},
                avg_sharpe=0,
                avg_profit=0,
                avg_drawdown=0,
                architecture_distribution={},
                timestamp=time.time()
            )

        sorted_agents = sorted(active, key=lambda a: a.metrics.sharpe_ratio, reverse=True)
        top = sorted_agents[0]

        arch_dist = {}
        for a in active:
            arch = a.config.architecture.value
            arch_dist[arch] = arch_dist.get(arch, 0) + 1

        return DashboardMetrics(
            generation=top.generation,
            population_size=len(agents),
            active_agents=len(active),
            top_performer=top.to_dict(),
            avg_sharpe=sum(a.metrics.sharpe_ratio for a in active) / len(active),
            avg_profit=sum(a.metrics.profit_pct for a in active) / len(active),
            avg_drawdown=sum(a.metrics.max_drawdown for a in active) / len(active),
            architecture_distribution=arch_dist,
            timestamp=time.time()
        )


class DashboardServer:
    def __init__(self, host: str = "0.0.0.0", port: int = 8000):
        self.host = host
        self.port = port
        self.app = FastAPI(title="EvoTrade Dashboard")
        self.aggregator = MetricsAggregator()
        self.orchestrator = None
        self.clients: List[WebSocket] = []

        self._setup_routes()

    def _setup_routes(self):
        @self.app.get("/")
        async def root():
            return HTMLResponse(self._get_html())

        @self.app.get("/api/metrics")
        async def get_metrics():
            if not self.orchestrator:
                return {"error": "No orchestrator connected"}

            stats = self.orchestrator.get_system_stats()
            top_agents = self.orchestrator.get_top_agents(10)

            metrics = self.aggregator.aggregate(self.orchestrator.population)

            return {
                "system": {
                    "generation": stats.generation,
                    "population_size": stats.population_size,
                    "active_agents": stats.active_agents,
                    "top_performance": stats.top_performance,
                    "avg_performance": stats.avg_performance,
                    "last_evolution": stats.last_evolution
                },
                "metrics": {
                    "avg_sharpe": metrics.avg_sharpe,
                    "avg_profit": metrics.avg_profit,
                    "avg_drawdown": metrics.avg_drawdown,
                    "architecture_distribution": metrics.architecture_distribution
                },
                "top_agents": top_agents
            }

        @self.app.websocket("/ws")
        async def websocket_endpoint(websocket: WebSocket):
            await websocket.accept()
            self.clients.append(websocket)

            try:
                while True:
                    data = await websocket.receive_text()
                    if data == "ping":
                        await websocket.send_json({"status": "pong"})
            except WebSocketDisconnect:
                self.clients.remove(websocket)

    async def broadcast_update(self, data: Dict):
        for client in self.clients[:]:
            try:
                await client.send_json(data)
            except:
                self.clients.remove(client)

    def set_orchestrator(self, orchestrator):
        self.orchestrator = orchestrator

    def start(self):
        import threading
        import uvicorn
        config = uvicorn.Config(self.app, host=self.host, port=self.port, log_level="warning")
        server = uvicorn.Server(config)

        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

    def _get_html(self) -> str:
        return """
<!DOCTYPE html>
<html>
<head>
    <title>EvoTrade AI Dashboard</title>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: 'Segoe UI', sans-serif; background: #0d1117; color: #c9d1d9; padding: 20px; }
        .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; }
        .header h1 { color: #58a6ff; }
        .stats-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin-bottom: 20px; }
        .stat-card { background: #161b22; padding: 20px; border-radius: 8px; border: 1px solid #30363d; }
        .stat-card h3 { color: #8b949e; font-size: 12px; text-transform: uppercase; }
        .stat-card .value { font-size: 28px; font-weight: bold; color: #58a6ff; }
        .grid { display: grid; grid-template-columns: 2fr 1fr; gap: 20px; }
        .panel { background: #161b22; padding: 20px; border-radius: 8px; border: 1px solid #30363d; }
        .panel h2 { color: #c9d1d9; margin-bottom: 15px; font-size: 18px; }
        table { width: 100%; border-collapse: collapse; }
        th, td { padding: 10px; text-align: left; border-bottom: 1px solid #30363d; }
        th { color: #8b949e; font-weight: 600; }
        .badge { padding: 3px 8px; border-radius: 4px; font-size: 11px; }
        .badge.positive { background: #238636; color: white; }
        .badge.negative { background: #da3633; color: white; }
    </style>
</head>
<body>
    <div class="header">
        <h1>🤖 EvoTrade AI Dashboard</h1>
        <div id="generation">Generation: <span>0</span></div>
    </div>

    <div class="stats-row">
        <div class="stat-card">
            <h3>Active Agents</h3>
            <div class="value" id="active-agents">0</div>
        </div>
        <div class="stat-card">
            <h3>Top Sharpe</h3>
            <div class="value" id="top-sharpe">0.00</div>
        </div>
        <div class="stat-card">
            <h3>Avg Profit %</h3>
            <div class="value" id="avg-profit">0.00%</div>
        </div>
        <div class="stat-card">
            <h3>Avg Drawdown</h3>
            <div class="value" id="avg-drawdown">0.00%</div>
        </div>
    </div>

    <div class="grid">
        <div class="panel">
            <h2>Top Performing Agents</h2>
            <table>
                <thead>
                    <tr>
                        <th>ID</th>
                        <th>Architecture</th>
                        <th>Strategy</th>
                        <th>Sharpe</th>
                        <th>Profit %</th>
                        <th>Win Rate</th>
                    </tr>
                </thead>
                <tbody id="top-agents"></tbody>
            </table>
        </div>
        <div class="panel">
            <h2>Architecture Distribution</h2>
            <canvas id="arch-chart"></canvas>
        </div>
    </div>

    <script>
        const ws = new WebSocket('ws://' + location.host + '/ws');

        async function fetchMetrics() {
            const response = await fetch('/api/metrics');
            return await response.json();
        }

        function updateUI(data) {
            document.querySelector('#generation span').textContent = data.system.generation;
            document.getElementById('active-agents').textContent = data.system.active_agents;
            document.getElementById('top-sharpe').textContent = data.system.top_performance.toFixed(2);
            document.getElementById('avg-profit').textContent = data.metrics.avg_profit.toFixed(2) + '%';
            document.getElementById('avg-drawdown').textContent = (data.metrics.avg_drawdown * 100).toFixed(2) + '%';

            const tbody = document.getElementById('top-agents');
            tbody.innerHTML = data.top_agents.map(a => `
                <tr>
                    <td>${a.id.substring(0, 8)}...</td>
                    <td><span class="badge">${a.architecture}</span></td>
                    <td>${a.strategy}</td>
                    <td>${a.metrics.sharpe_ratio.toFixed(2)}</td>
                    <td class="${a.metrics.profit_pct >= 0 ? 'badge positive' : 'badge negative'}">
                        ${a.metrics.profit_pct.toFixed(2)}%
                    </td>
                    <td>${(a.metrics.win_rate * 100).toFixed(1)}%</td>
                </tr>
            `).join('');

            updateChart(data.metrics.architecture_distribution);
        }

        let chart;
        function updateChart(dist) {
            const ctx = document.getElementById('arch-chart').getContext('2d');
            if (chart) chart.destroy();

            chart = new Chart(ctx, {
                type: 'doughnut',
                data: {
                    labels: Object.keys(dist),
                    datasets: [{
                        data: Object.values(dist),
                        backgroundColor: ['#58a6ff', '#238636', '#da3633', '#a371f7', '#f0883e']
                    }]
                },
                options: { responsive: true }
            });
        }

        async function loop() {
            try {
                const data = await fetchMetrics();
                updateUI(data);
            } catch(e) { console.error(e); }
            setTimeout(loop, 2000);
        }

        loop();
    </script>
</body>
</html>
"""