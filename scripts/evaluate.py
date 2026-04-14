from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from qa_pipeline.bootstrap import ensure_vector_store
from qa_pipeline.evaluation.metrics import (
    exact_match_score,
    groundedness_score,
    retrieval_hit_rate,
    semantic_similarity,
    token_f1_score,
)
from qa_pipeline.io_utils import write_json
from qa_pipeline.rag.pipeline import QAPipeline
from qa_pipeline.schemas import EvalExample
from qa_pipeline.settings import get_config


def main() -> None:
    config = get_config()
    ensure_vector_store()

    dataset_path = config.eval_data_dir / "questions.json"
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    examples = [EvalExample(**row) for row in payload["examples"]]
    pipeline = QAPipeline(config.artifact_dir / "vector_store")

    rows = []
    for example in examples:
        response = pipeline.answer(example.question)
        retrieved_sources = [item.title for item in response.context]
        row = {
            "question": example.question,
            "reference_answer": example.reference_answer,
            "predicted_answer": response.answer,
            "sources": response.sources,
            "metrics": {
                "exact_match": exact_match_score(response.answer, example.reference_answer),
                "token_f1": token_f1_score(response.answer, example.reference_answer),
                "semantic_similarity": semantic_similarity(response.answer, example.reference_answer),
                "groundedness": groundedness_score(
                    response.answer,
                    [item.text for item in response.context],
                ),
                "retrieval_hit_rate": retrieval_hit_rate(
                    example.expected_sources,
                    retrieved_sources,
                ),
            },
        }
        rows.append(row)

    metric_names = list(rows[0]["metrics"].keys()) if rows else []
    summary = {
        metric: sum(row["metrics"][metric] for row in rows) / len(rows) for metric in metric_names
    } if rows else {}
    output = {"summary": summary, "examples": rows}

    output_path = config.artifact_dir / "evaluation" / "results.json"
    write_json(output_path, output)
    markdown_path = config.artifact_dir / "evaluation" / "summary.md"
    markdown_lines = [
        "# Evaluation Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    for metric, value in summary.items():
        markdown_lines.append(f"| {metric} | {value:.3f} |")

    markdown_lines.extend(["", "## Sample Outputs", ""])
    for row in rows:
        markdown_lines.extend(
            [
                f"### {row['question']}",
                f"- Predicted answer: {row['predicted_answer']}",
                f"- Sources: {', '.join(row['sources']) if row['sources'] else 'None'}",
                "",
            ]
        )
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(markdown_lines), encoding="utf-8")
    print(f"Saved evaluation report to {output_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
