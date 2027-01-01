"""Journalisation minimale des experiences dans MLflow (API REST, sans dependance)."""
from __future__ import annotations

import os
import re
import time

import httpx


def _clean_key(key: object) -> str:
    """MLflow n'accepte que alphanumeriques, _, -, ., / et espace dans les noms."""
    return re.sub(r"[^A-Za-z0-9_.\-/ ]", "_", str(key))


def tracking_uri() -> str | None:
    uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    return uri.rstrip("/") if uri else None


def log_run(experiment_name: str, run_name: str, params: dict, metrics: dict) -> bool:
    """Cree un run MLflow et enregistre parametres + metriques. Retourne False si MLflow absent."""
    base = tracking_uri()
    if not base:
        return False
    try:
        with httpx.Client(timeout=10.0) as client:
            found = client.post(
                f"{base}/api/2.0/mlflow/experiments/search", json={"max_results": 1000}
            )
            found.raise_for_status()
            experiments = found.json().get("experiments", [])
            experiment = next((e for e in experiments if e.get("name") == experiment_name), None)
            if experiment is None:
                created = client.post(
                    f"{base}/api/2.0/mlflow/experiments/create", json={"name": experiment_name}
                )
                created.raise_for_status()
                experiment_id = created.json().get("experiment_id")
            else:
                experiment_id = experiment.get("experiment_id")
            now_ms = int(time.time() * 1000)
            run = client.post(
                f"{base}/api/2.0/mlflow/runs/create",
                json={
                    "experiment_id": experiment_id,
                    "start_time": now_ms,
                    "tags": [{"key": "mlflow.runName", "value": run_name}],
                },
            )
            run.raise_for_status()
            run_id = run.json()["run"]["info"]["run_id"]
            payload = {
                "run_id": run_id,
                "params": [{"key": _clean_key(k), "value": str(v)} for k, v in params.items()],
                "metrics": [
                    {"key": _clean_key(k), "value": float(v), "timestamp": now_ms, "step": 0}
                    for k, v in metrics.items()
                    if isinstance(v, (int, float))
                ],
            }
            logged = client.post(f"{base}/api/2.0/mlflow/runs/log-batch", json=payload)
            logged.raise_for_status()
            client.post(
                f"{base}/api/2.0/mlflow/runs/update",
                json={"run_id": run_id, "status": "FINISHED", "end_time": int(time.time() * 1000)},
            )
            return True
    except Exception:
        return False
