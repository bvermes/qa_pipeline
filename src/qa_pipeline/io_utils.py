from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, TypeVar

from pydantic import BaseModel


ModelT = TypeVar("ModelT", bound=BaseModel)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: dict) -> None:
    ensure_parent(path)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[BaseModel]) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as file_handle:
        for row in rows:
            file_handle.write(row.model_dump_json())
            file_handle.write("\n")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path, model_cls: type[ModelT]) -> list[ModelT]:
    rows: list[ModelT] = []
    with path.open("r", encoding="utf-8") as file_handle:
        for line in file_handle:
            if line.strip():
                rows.append(model_cls.model_validate_json(line))
    return rows
