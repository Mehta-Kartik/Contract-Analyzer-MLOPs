import os
import json
import time
import tempfile
from contextlib import contextmanager

import mlflow


MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "Contract-Analyzer-RAG")


def setup_mlflow():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)


@contextmanager
def start_run(run_name: str, tags: dict | None = None):
    setup_mlflow()
    with mlflow.start_run(run_name=run_name):
        if tags:
            mlflow.set_tags(tags)
        start_time = time.perf_counter()
        try:
            yield
        finally:
            total_time = time.perf_counter() - start_time
            mlflow.log_metric("run_duration_sec", round(total_time, 4))


def log_ingestion_run(
    contract_name: str,
    embedding_model: str,
    num_main_clauses: int,
    num_subclauses: int,
    num_chunks: int,
    parse_time_sec: float,
    embed_time_sec: float,
    chroma_ingest_time_sec: float,
    total_ingestion_time_sec: float
):
    mlflow.log_params({
        "contract_name": contract_name,
        "embedding_model": embedding_model,
        "num_main_clauses": num_main_clauses,
        "num_subclauses": num_subclauses,
        "num_chunks": num_chunks
    })

    mlflow.log_metrics({
        "parse_time_sec": round(parse_time_sec, 4),
        "embed_time_sec": round(embed_time_sec, 4),
        "chroma_ingest_time_sec": round(chroma_ingest_time_sec, 4),
        "total_ingestion_time_sec": round(total_ingestion_time_sec, 4)
    })


def log_retrieval_run(
    contract_name: str,
    query: str,
    retrieval_mode: str,
    top_k: int,
    embedding_model: str,
    latency_sec: float,
    exact_match_found: int,
    recall_at_5: float | None = None,
    clause_retrieval_accuracy: float | None = None
):
    mlflow.log_params({
        "contract_name": contract_name,
        "query": query,
        "retrieval_mode": retrieval_mode,
        "top_k": top_k,
        "embedding_model": embedding_model,
    })

    metrics = {
        "retrieval_latency_sec": round(latency_sec, 4),
        "exact_match_found": int(exact_match_found),
    }

    if recall_at_5 is not None:
        metrics["recall_at_5"] = round(recall_at_5, 4)

    if clause_retrieval_accuracy is not None:
        metrics["clause_retrieval_accuracy"] = round(clause_retrieval_accuracy, 4)

    mlflow.log_metrics(metrics)

def log_json_artifact(data: dict, artifact_filename: str, artifact_path: str = "debug"):
    with tempfile.TemporaryDirectory() as tmpdir:
        file_path = os.path.join(tmpdir, artifact_filename)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        mlflow.log_artifact(file_path, artifact_path=artifact_path)