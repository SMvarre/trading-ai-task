import multiprocessing as mp
import time
import logging
import signal
import sys
from typing import List, Dict, Any, Optional
import torch

logger = logging.getLogger(__name__)


class WorkerProcess(mp.Process):
    def __init__(self, worker_id: int, task_queue: mp.Queue, result_queue: mp.Queue, agent_ids: List[str]):
        super().__init__()
        self.worker_id = worker_id
        self.task_queue = task_queue
        self.result_queue = result_queue
        self.agent_ids = agent_ids
        self.running = True

    def run(self):
        logger.info(f"Worker {self.worker_id} started with {len(self.agent_ids)} agents")

        signal.signal(signal.SIGTERM, self._signal_handler)
        signal.signal(signal.SIGINT, self._signal_handler)

        torch.set_num_threads(2)

        while self.running:
            try:
                task = self.task_queue.get(timeout=1)
                if task is None:
                    break

                result = self._process_task(task)
                self.result_queue.put(result)

            except mp.queues.Empty:
                continue
            except Exception as e:
                logger.error(f"Worker {self.worker_id} error: {e}")
                self.result_queue.put({"error": str(e), "worker_id": self.worker_id})

        logger.info(f"Worker {self.worker_id} stopped")

    def _process_task(self, task: Dict) -> Dict:
        task_type = task.get("type")

        if task_type == "predict":
            return self._handle_predict(task)
        elif task_type == "backtest":
            return self._handle_backtest(task)
        elif task_type == "train":
            return self._handle_train(task)
        else:
            return {"error": "Unknown task type"}

    def _handle_predict(self, task: Dict) -> Dict:
        return {"type": "prediction_complete", "worker_id": self.worker_id}

    def _handle_backtest(self, task: Dict) -> Dict:
        return {"type": "backtest_complete", "worker_id": self.worker_id}

    def _handle_train(self, task: Dict) -> Dict:
        return {"type": "training_complete", "worker_id": self.worker_id}

    def _signal_handler(self, signum, frame):
        logger.info(f"Worker {self.worker_id} received signal {signum}")
        self.running = False


class WorkerPool:
    def __init__(self, num_workers: int = 3):
        self.num_workers = num_workers
        self.workers: List[WorkerProcess] = []
        self.task_queue = mp.Queue()
        self.result_queue = mp.Queue()

    def start(self, agent_assignments: Dict[int, List[str]]):
        for worker_id, agent_ids in agent_assignments.items():
            worker = WorkerProcess(worker_id, self.task_queue, self.result_queue, agent_ids)
            worker.start()
            self.workers.append(worker)

        logger.info(f"Started {len(self.workers)} workers")

    def submit_task(self, task: Dict):
        self.task_queue.put(task)

    def get_result(self, timeout: float = 5.0) -> Optional[Dict]:
        try:
            return self.result_queue.get(timeout=timeout)
        except:
            return None

    def shutdown(self):
        for _ in range(self.num_workers):
            self.task_queue.put(None)

        for worker in self.workers:
            worker.join(timeout=5)
            if worker.is_alive():
                worker.terminate()

        logger.info("Worker pool shutdown complete")


class GPUManager:
    def __init__(self):
        self.available = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.available else "cpu")

    def get_device(self):
        return self.device

    def optimize_batch(self, model, inputs: torch.Tensor) -> torch.Tensor:
        inputs = inputs.to(self.device)
        with torch.no_grad():
            return model(inputs)

    def get_memory_info(self) -> Dict:
        if not self.available:
            return {"available": False}

        return {
            "available": True,
            "memory_allocated": torch.cuda.memory_allocated() / 1e9,
            "memory_reserved": torch.cuda.memory_reserved() / 1e9
        }