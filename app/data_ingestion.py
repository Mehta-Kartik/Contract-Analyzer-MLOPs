import os
import json
import time
from typing import Dict, Any

from clause_parser import parse_clauses
from vectorstore_ingestor import ingest_to_chroma
from config import DataIngestionConfig
from logger import logging
from artifacts import DataIngestionArtifact
from mlflow_utils import start_run, log_ingestion_run, log_json_artifact

from voyage_embeddings import VoyageEmbeddingFunction


def _load_parsed_json(json_path: str) -> Dict[str, Any]:
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _count_clauses(parsed_data: Dict[str, Any]) -> tuple[int, int, int]:
    clauses = parsed_data.get("clauses", [])

    num_main_clauses = 0
    num_subclauses = 0

    for clause in clauses:
        clause_id = str(clause.get("clause_id", "")).strip()
        if "." in clause_id:
            num_subclauses += 1
        else:
            num_main_clauses += 1

    num_chunks = len(clauses)
    return num_main_clauses, num_subclauses, num_chunks


def run_data_ingestion_pipeline(dataingestionconfig: DataIngestionConfig):
    """
    Orchestrates the full data ingestion pipeline:
      Step 1: Parse .docx contract into structured clause JSON.
      Step 2: Ingest clause JSON into ChromaDB using Voyage embeddings.
      Step 3: Log ingestion metadata + metrics to MLflow.
    """

    config = dataingestionconfig
    embedding_model_name = "voyage-law-2"

    logging.info("Data ingestion pipeline started.")

    with start_run(
        run_name=f"ingestion_{config.collection_name}",
        tags={
            "stage": "data_ingestion",
            "component": "contract_analyzer_rag",
            "vector_db": "chroma",
            "embedding_provider": "voyage"
        }
    ):
        mlflow_contract_name = os.path.splitext(os.path.basename(config.file_path))[0]

        embedding_fn = VoyageEmbeddingFunction(model=embedding_model_name)

        total_start = time.perf_counter()

        # Step 1: Parse DOCX to JSON
        logging.info("Step 1: Clause parsing started.")
        parse_start = time.perf_counter()

        json_path = parse_clauses(
            file_path_docx=config.file_path,
            output_path=config.output_path
        )

        parse_time_sec = time.perf_counter() - parse_start
        logging.info("Step 1: Clause parsing completed.")

        parsed_data = _load_parsed_json(json_path)
        num_main_clauses, num_subclauses, num_chunks = _count_clauses(parsed_data)

        # Step 2: Ingest JSON to ChromaDB
        logging.info("Step 2: ChromaDB ingestion started.")
        chroma_start = time.perf_counter()

        ingest_to_chroma(
            json_path=json_path,
            chroma_db_dir=config.chroma_db_dir,
            collection_name=config.collection_name,
            embedding_function=embedding_fn
        )

        chroma_ingest_time_sec = time.perf_counter() - chroma_start
        logging.info("Step 2: ChromaDB ingestion completed.")

        total_ingestion_time_sec = time.perf_counter() - total_start

        # MLflow logging
        log_ingestion_run(
            contract_name=mlflow_contract_name,
            embedding_model=embedding_model_name,
            num_main_clauses=num_main_clauses,
            num_subclauses=num_subclauses,
            num_chunks=num_chunks,
            parse_time_sec=parse_time_sec,
            embed_time_sec=0.0,
            chroma_ingest_time_sec=chroma_ingest_time_sec,
            total_ingestion_time_sec=total_ingestion_time_sec
        )

        log_json_artifact(
            data=parsed_data,
            artifact_filename=f"{config.collection_name}_parsed_contract.json",
            artifact_path="parsed_contracts"
        )

        logging.info("Data ingestion pipeline completed successfully.")

    dataingestionartifact = DataIngestionArtifact(
        chroma_db_dir=config.chroma_db_dir,
        collection_name=config.collection_name
    )

    return dataingestionartifact


if __name__ == "__main__":
    config = DataIngestionConfig()
    artifact = run_data_ingestion_pipeline(config)
    print(artifact)