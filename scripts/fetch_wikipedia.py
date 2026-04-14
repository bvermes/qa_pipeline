from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from qa_pipeline.ingestion.wikipedia import fetch_wikipedia_page
from qa_pipeline.io_utils import write_jsonl
from qa_pipeline.settings import get_config


def main() -> None:
    config = get_config()
    documents = []
    for page in config.dataset.pages:
        documents.append(fetch_wikipedia_page(title=page.title, group=page.group))

    output_path = config.raw_data_dir / "wiki_pages.jsonl"
    write_jsonl(output_path, documents)
    print(f"Saved {len(documents)} documents to {output_path}")


if __name__ == "__main__":
    main()
