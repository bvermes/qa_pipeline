from __future__ import annotations

from datetime import datetime, timezone
import re

import requests

from qa_pipeline.schemas import DocumentRecord
from qa_pipeline.settings import USER_AGENT


API_URL = "https://en.wikipedia.org/w/api.php"


def slugify_title(title: str) -> str:
    slug = title.strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "-", slug)
    return slug.strip("-")


def clean_extract(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fetch_wikipedia_page(title: str, group: str) -> DocumentRecord:
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts|info",
        "inprop": "url",
        "explaintext": 1,
        "redirects": 1,
        "titles": title,
    }
    response = requests.get(
        API_URL,
        params=params,
        headers={"User-Agent": USER_AGENT},
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    page = next(iter(payload["query"]["pages"].values()))

    if "missing" in page:
        raise ValueError(f"Wikipedia page not found: {title}")

    resolved_title = page["title"]
    extract = clean_extract(page.get("extract", ""))
    full_url = page.get("fullurl", f"https://en.wikipedia.org/wiki/{resolved_title.replace(' ', '_')}")

    return DocumentRecord(
        doc_id=slugify_title(resolved_title),
        title=resolved_title,
        group=group,
        source="Wikipedia",
        source_url=full_url,
        fetched_at=datetime.now(timezone.utc).isoformat(),
        text=extract,
    )
