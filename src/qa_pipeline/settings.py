from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml


ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT_DIR / "config"
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
EVAL_DATA_DIR = DATA_DIR / "eval"
ARTIFACT_DIR = ROOT_DIR / "artifacts"
USER_AGENT = "qa-pipeline-assignment/0.1 (local interview project)"


@dataclass(frozen=True)
class PageConfig:
    title: str
    group: str


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    language: str
    source: str
    description: str
    pages: tuple[PageConfig, ...]


@dataclass(frozen=True)
class PipelineConfig:
    embedding_model: str
    reranker_model: str
    generator_model: str
    chunk_size_words: int
    chunk_overlap_words: int
    retrieve_k: int
    rerank_k: int
    max_new_tokens: int
    low_relevance_threshold: float


@dataclass(frozen=True)
class AppConfig:
    dataset: DatasetConfig
    pipeline: PipelineConfig
    root_dir: Path = ROOT_DIR
    config_dir: Path = CONFIG_DIR
    data_dir: Path = DATA_DIR
    raw_data_dir: Path = RAW_DATA_DIR
    eval_data_dir: Path = EVAL_DATA_DIR
    artifact_dir: Path = ARTIFACT_DIR


def _read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file_handle:
        return yaml.safe_load(file_handle)


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    dataset_payload = _read_yaml(CONFIG_DIR / "dataset.yaml")["dataset"]
    pipeline_payload = _read_yaml(CONFIG_DIR / "pipeline.yaml")["pipeline"]

    dataset = DatasetConfig(
        name=dataset_payload["name"],
        language=dataset_payload["language"],
        source=dataset_payload["source"],
        description=dataset_payload["description"],
        pages=tuple(PageConfig(**page) for page in dataset_payload["pages"]),
    )
    pipeline = PipelineConfig(**pipeline_payload)
    return AppConfig(dataset=dataset, pipeline=pipeline)
